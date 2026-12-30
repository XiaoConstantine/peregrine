// File-only, on-device speech transcription for Glimmer. Audio travels
// over stdin and never becomes a path or microphone input. No asset requests,
// locale substitution, network recognizer, or transcription diagnostics.
import AudioToolbox
import AVFAudio
import Darwin
import Foundation
import Speech

private let maxBytes = 8 * 1024 * 1024
private let maxSeconds = 60

private enum Failure: Int32, Error {
    case unavailable = 64
    case invalidAudio = 65
    case tooLong = 66
    case noSpeech = 67
    case recognition = 68
}

// AudioToolbox receives the lifetime-bounded input buffer via read callbacks.
// Do not give it a URL, a user-supplied filename or permission to open a file.
private struct Source {
    let bytes: UnsafeRawBufferPointer
}

private let readData: AudioFile_ReadProc = { opaque, position, requested, dest, actual in
    actual.pointee = 0
    guard position >= 0 else { return kAudioFilePositionError }
    let bytes = opaque.assumingMemoryBound(to: Source.self).pointee.bytes
    if position >= bytes.count || requested == 0 { return noErr }
    let count = min(bytes.count - Int(position), Int(requested))
    dest.copyMemory(from: bytes.baseAddress!.advanced(by: Int(position)), byteCount: count)
    actual.pointee = UInt32(count)
    return noErr
}

private let dataSize: AudioFile_GetSizeProc = { opaque in
    Int64(opaque.assumingMemoryBound(to: Source.self).pointee.bytes.count)
}

private func input() throws -> Data {
    var data = Data()
    while let bytes = try FileHandle.standardInput.read(upToCount: 65536), !bytes.isEmpty {
        guard bytes.count <= maxBytes - data.count else { throw Failure.tooLong }
        data.append(bytes)
    }
    guard data.count >= 12 else { throw Failure.invalidAudio }
    return data
}

private func decode(_ bytes: Data, kind: String, format: AVAudioFormat) throws -> [AVAudioPCMBuffer] {
    let wav = kind == "wav"
    guard wav || kind == "mp3" else { throw Failure.invalidAudio }
    let expected = wav ? kAudioFileWAVEType : kAudioFileMP3Type
    return try bytes.withUnsafeBytes { raw in
        var data = Source(bytes: raw)
        return try withUnsafeMutablePointer(to: &data) { address in
            var file: AudioFileID?
            guard AudioFileOpenWithCallbacks(address, readData, nil, dataSize, nil, expected, &file) == noErr,
                  let file else { throw Failure.invalidAudio }
            defer { AudioFileClose(file) }
            var type: AudioFileTypeID = 0
            var size = UInt32(MemoryLayout.size(ofValue: type))
            guard AudioFileGetProperty(file, kAudioFilePropertyFileFormat, &size, &type) == noErr,
                  type == expected else { throw Failure.invalidAudio }
            var src = AudioStreamBasicDescription()
            size = UInt32(MemoryLayout.size(ofValue: src))
            guard AudioFileGetProperty(file, kAudioFilePropertyDataFormat, &size, &src) == noErr,
                  src.mFormatID == (wav ? kAudioFormatLinearPCM : kAudioFormatMPEGLayer3),
                  (1...2).contains(src.mChannelsPerFrame),
                  (8000...96000).contains(src.mSampleRate) else { throw Failure.invalidAudio }

            var ext: ExtAudioFileRef?
            guard ExtAudioFileWrapAudioFileID(file, false, &ext) == noErr, let ext else { throw Failure.invalidAudio }
            defer { ExtAudioFileDispose(ext) }
            let stream = format.streamDescription
            guard format.channelCount == 1, (8000...96000).contains(format.sampleRate),
                  ExtAudioFileSetProperty(ext, kExtAudioFileProperty_ClientDataFormat,
                                           UInt32(MemoryLayout<AudioStreamBasicDescription>.size), stream) == noErr
            else { throw Failure.invalidAudio }
            // Bound the decoded frames independently of container metadata
            // (MP3 duration can be estimated or absent).
            var remaining = maxSeconds * Int(format.sampleRate)
            var result: [AVAudioPCMBuffer] = []
            while true {
                var frames = AVAudioFrameCount(min(remaining + 1, 8192))
                guard let part = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else {
                    throw Failure.invalidAudio
                }
                // Expose the writable capacity to AudioToolbox. An empty
                // AVAudioPCMBuffer otherwise advertises zero bytes.
                part.frameLength = frames
                guard ExtAudioFileRead(ext, &frames, part.mutableAudioBufferList) == noErr else {
                    throw Failure.invalidAudio
                }
                if frames == 0 { break }
                guard frames <= remaining, result.count < 1024 else { throw Failure.tooLong }
                remaining -= Int(frames)
                part.frameLength = frames
                result.append(part)
            }
            guard !result.isEmpty else { throw Failure.invalidAudio }
            return result
        }
    }
}

@available(macOS 26.0, *)
private func installed(_ name: String) async throws -> Locale {
    func key(_ name: String) -> String {
        name.lowercased().replacingOccurrences(of: "_", with: "-")
    }
    guard SpeechTranscriber.isAvailable,
          let locale = await SpeechTranscriber.installedLocales.first(where: { key($0.identifier) == key(name) })
    else { throw Failure.unavailable }
    return locale
}

@available(macOS 26.0, *)
private func transcribe(_ bytes: Data, kind: String, locale: Locale) async throws -> String {
    let transcriber = SpeechTranscriber(locale: locale, preset: .transcription)
    // installed() already requires an exact match in installedLocales.
    // A usable system locale can report .supported in AssetInventory when
    // this app has no reservation. Never reserve or request an installation.
    guard !transcriber.selectedLocales.isEmpty,
          let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
    else { throw Failure.unavailable }
    let buffers = try decode(bytes, kind: kind, format: format)
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let results = transcriber.results
    let reader = Task {
        var text = ""
        for try await result in results where result.isFinal {
            text += String(result.text.characters)
            if text.utf8.count > 65536 { throw Failure.tooLong }
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
    do {
        let sequence = AsyncStream<AnalyzerInput>.makeStream()
        for buffer in buffers {
            sequence.continuation.yield(AnalyzerInput(buffer: buffer))
        }
        sequence.continuation.finish()
        if let end = try await analyzer.analyzeSequence(sequence.stream) {
            try await analyzer.finalizeAndFinish(through: end)
        } else {
            await analyzer.cancelAndFinishNow()
        }
        let text = try await reader.value
        if text.isEmpty { throw Failure.noSpeech }
        return text
    } catch {
        reader.cancel()
        await analyzer.cancelAndFinishNow()
        throw error
    }
}

@main
private struct LocalSpeech {
    static func main() async {
        // Even a stalled codec or system service cannot hold a worker forever.
        _ = alarm(90)
        do {
            let args = CommandLine.arguments
            guard args.count == 3 else { throw Failure.unavailable }
            if args[1] == "codec" && args[2] == "check" {
                guard AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1) != nil else {
                    throw Failure.unavailable
                }
                return
            }
            if args[1] == "decode" || args[1] == "pcm" {
                let pcm = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
                let chunks = try decode(input(), kind: args[2], format: pcm)
                if args[1] == "decode" {
                    print(chunks.reduce(0) { $0 + Int($1.frameLength) })
                } else {
                    // Native Float32 is little-endian on Apple Silicon.
                    for part in chunks {
                        guard let samples = part.floatChannelData else { throw Failure.invalidAudio }
                        let data = Data(bytes: samples[0], count: Int(part.frameLength) * MemoryLayout<Float>.size)
                        try FileHandle.standardOutput.write(contentsOf: data)
                    }
                }
                return
            }
            guard #available(macOS 26.0, *) else { throw Failure.unavailable }
            if args[1] == "check" {
                _ = try await installed(args[2])
                return
            }
            let data = try input()
            let locale = try await installed(args[2])
            let text = try await transcribe(data, kind: args[1], locale: locale)
            try FileHandle.standardOutput.write(contentsOf: Data(text.utf8))
        } catch let e as Failure {
            exit(e.rawValue)
        } catch {
            exit(Failure.recognition.rawValue)
        }
    }
}
