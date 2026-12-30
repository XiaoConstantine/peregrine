//! One offline dictation per process. No network, audio device or user paths.
//! The parent handles WAV/MP3 decoding and resource limits. Native TinyASR
//! defaults to one CPU thread. Do not enable the optional C or thread APIs.
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::{env, fs, process};
use tinyasr::{Event, Files, Models, Session, Transcription, Word, lid};

include!("models.rs"); // generated from lock.json by scripts/tinyasr_setup.py

const RATE: usize = tinyasr::SAMPLE_RATE as usize;
const SAMPLES: usize = RATE * 60;
const MAX_TEXT: usize = 65536;
const UNAVAILABLE: i32 = 64;
const INVALID: i32 = 65;
const TOO_LONG: i32 = 66;
const NO_SPEECH: i32 = 67;
const FAILED: i32 = 68;
type Result<T> = std::result::Result<T, i32>;

unsafe extern "C" {
    fn CC_SHA256(data: *const u8, len: u32, digest: *mut u8) -> *mut u8;
    fn alarm(seconds: u32) -> u32;
}

// Hash the very buffer handed to the parser, even after a successful
// startup check. The files can have changed since the previous request.
fn asset(name: &str) -> Result<Vec<u8>> {
    let &(_, size, expected) = MODELS.iter().find(|a| a.0 == name).ok_or(UNAVAILABLE)?;
    let path = env::current_exe().map_err(|_| UNAVAILABLE)?.with_file_name(name);
    let file = fs::OpenOptions::new().read(true)
        .custom_flags(0x100 | 0x04) // Darwin O_NOFOLLOW | O_NONBLOCK
        .open(path).map_err(|_| UNAVAILABLE)?;
    let meta = file.metadata().map_err(|_| UNAVAILABLE)?;
    if !meta.is_file() || meta.len() != size as u64 || size > 64 << 20 {
        return Err(UNAVAILABLE);
    }
    let mut data = Vec::with_capacity(size);
    file.take(size as u64 + 1).read_to_end(&mut data).map_err(|_| UNAVAILABLE)?;
    if data.len() != size { return Err(UNAVAILABLE); }
    let mut digest = [0u8; 32];
    // SAFETY: the size bound fits CC_LONG and the result is a 32-byte digest.
    unsafe { CC_SHA256(data.as_ptr(), size as u32, digest.as_mut_ptr()); }
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    if hex != expected { return Err(UNAVAILABLE); }
    Ok(data)
}

fn load(language: &str, vad: &[u8]) -> Result<Models> {
    let path = match language {
        "en" => "en-es-it-pt.tzf",
        "zh" | "zh-Hant" => "zh.tzf",
        _ => return Err(UNAVAILABLE),
    };
    let mut model = Models::load(Files { asr: &asset(path)?, vad }).map_err(|_| UNAVAILABLE)?;
    model.set_para(Some(&asset("tinypar.tpar")?)).map_err(|_| UNAVAILABLE)?;
    let codes = model.langs();
    // TinyASR maps a bare "zh" to its first variant. Pin that default.
    if (language == "en" && !codes.contains(&"en"))
        || (language != "en" && codes != ["zh-Hans", "zh-Hant"])
    {
        return Err(UNAVAILABLE);
    }
    Ok(model)
}

fn identifier(vad: &[u8]) -> Result<lid::Model> {
    let mut model = lid::Model::from_bytes(&asset("tinylid.bin")?).map_err(|_| UNAVAILABLE)?;
    model.set_vad(vad).map_err(|_| UNAVAILABLE)?;
    Ok(model)
}

fn append(text: &mut String, words: Vec<Word>) -> Result<()> {
    for word in words {
        if !word.join && !text.is_empty() { text.push(' '); }
        text.push_str(&word.text);
        if text.len() > MAX_TEXT { return Err(TOO_LONG); }
    }
    Ok(())
}

fn file(lang: &str, vad: &[u8]) -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().take((SAMPLES * 4 + 1) as u64)
        .read_to_end(&mut bytes).map_err(|_| INVALID)?;
    if bytes.len() > SAMPLES * 4 { return Err(TOO_LONG); }
    if bytes.is_empty() || bytes.len() % 4 != 0 { return Err(INVALID); }
    let mut pcm = Vec::with_capacity(bytes.len() / 4);
    for b in bytes.chunks_exact(4) {
        let x = f32::from_le_bytes(b.try_into().unwrap());
        if !x.is_finite() { return Err(INVALID); }
        pcm.push(x.clamp(-1.0, 1.0));
    }
    let selected;
    let lang = if lang == "auto" {
        selected = identifier(vad)?.detect(&pcm, &["en", "zh"]).ok_or(NO_SPEECH)?.0;
        &selected
    } else { lang };
    let models = load(lang, vad)?;
    let text = recognize(&models, lang, &pcm)?;
    write!(io::stdout().lock(), "{lang}\n{}", text.trim()).map_err(|_| FAILED)
}

fn recognize(models: &Models, lang: &str, pcm: &[f32]) -> Result<String> {
    let mut job = Transcription::new(models, lang, tinyasr::DEFAULT_BEAM).map_err(|_| FAILED)?;
    job.push(pcm);
    job.finish();
    let mut text = String::new();
    for words in job { append(&mut text, words)?; }
    if text.trim().is_empty() { return Err(NO_SPEECH); }
    Ok(text)
}

// Little-endian size (including tag) and bytes. A zero size acknowledges a
// chunk, so neither peer ever needs to write and drain a full pipe at once.
fn packet(out: &mut impl Write, tag: u8, payload: &[u8]) -> Result<()> {
    out.write_all(&((payload.len() + 1) as u32).to_le_bytes())
        .and_then(|_| out.write_all(&[tag]))
        .and_then(|_| out.write_all(payload)).map_err(|_| FAILED)
}

fn ack(out: &mut impl Write) -> Result<()> {
    out.write_all(&0u32.to_le_bytes()).and_then(|_| out.flush()).map_err(|_| FAILED)
}

fn events(out: &mut impl Write, committed: &mut String, base: usize, offset: usize, updates: Vec<Event>) -> Result<()> {
    for event in updates {
        match event {
            Event::Commit(words) => {
                append(committed, words)?;
                packet(out, b'C', committed.as_bytes())?;
            }
            Event::Replace(words) => {
                committed.truncate(base);
                append(committed, words)?;
                packet(out, b'R', committed.as_bytes())?;
            }
            Event::Partial { open, tail } => {
                let mut visible = committed.clone();
                append(&mut visible, open)?;
                append(&mut visible, tail)?;
                packet(out, b'P', visible.as_bytes())?;
            }
            Event::Eou { at, p } => {
                let at = at + offset as f32 / RATE as f32;
                let pair = [at.to_le_bytes(), p.to_le_bytes()].concat();
                packet(out, b'E', &pair)?;
            }
        }
    }
    Ok(())
}

// The client sends 16 kHz signed little-endian PCM. Zero bytes means finish.
fn chunk(input: &mut impl Read, total: &mut usize, pcm: &mut Vec<f32>) -> Result<bool> {
    let mut size = [0u8; 4];
    input.read_exact(&mut size).map_err(|_| INVALID)?;
    let n = u32::from_le_bytes(size) as usize;
    if n == 0 { return Ok(true); }
    if n > RATE || n % 2 != 0 { return Err(INVALID); }
    *total += n / 2;
    if *total > SAMPLES { return Err(TOO_LONG); }
    let mut data = [0u8; RATE];
    input.read_exact(&mut data[..n]).map_err(|_| INVALID)?;
    pcm.extend(data[..n].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0));
    Ok(false)
}

fn live(lang: &str, vad: &[u8]) -> Result<()> {
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut total = 0;
    let mut pcm = Vec::with_capacity(SAMPLES);
    let mut end;
    let mut selected = lang.to_owned();
    if lang == "auto" {
        // Take a confident one-second decision early, otherwise wait for
        // two seconds (or EOF). Retry once a second through leading silence.
        // Replay the buffered onset once, never switch languages mid-stream.
        let id = identifier(vad)?;
        let mut next = RATE;
        loop {
            end = chunk(&mut input, &mut total, &mut pcm)?;
            if end || total >= next {
                let recent = &pcm[total.saturating_sub(3 * RATE)..];
                if let Some((code, p)) = id.detect(recent, &["en", "zh"])
                    && (end || total >= 2 * RATE || p >= 0.95)
                {
                    selected = code;
                    break;
                }
                if end { return Err(NO_SPEECH); }
                next += RATE;
            }
            ack(&mut out)?;
        }
    } else {
        end = chunk(&mut input, &mut total, &mut pcm)?;
    }
    let models = load(&selected, vad)?;
    let fresh = || Session::new(&models, &selected, tinyasr::Options {
        low_cpu: true, ..Default::default()
    }).map_err(|_| FAILED);
    let mut session = fresh()?;
    packet(&mut out, b'L', selected.as_bytes())?;
    // A live Session can repeatedly re-decode an unbroken sentence.
    // Bound that work independently of pauses. Keep at most 3.7 MiB
    // of original PCM for the final file pass.
    const WINDOW: usize = 8 * RATE;
    let mut committed = String::new();
    let (mut base, mut offset, mut fed) = (0, 0, 0);
    loop {
        while fed < pcm.len() {
            if fed - offset == WINDOW {
                events(&mut out, &mut committed, base, offset, session.finish())?;
                session = fresh()?;
                base = committed.len();
                offset = fed;
            }
            let to = pcm.len().min(fed + RATE / 2).min(offset + WINDOW);
            let updates = session.push(&pcm[fed..to]);
            events(&mut out, &mut committed, base, offset, updates)?;
            fed = to;
        }
        if end { break; }
        ack(&mut out)?;
        end = chunk(&mut input, &mut total, &mut pcm)?;
    }
    // Session::finish and file transcription can disagree even on short
    // clips cut mid-word. Give the final text the same decoder and context
    // as POST, including any audio that crossed a live window boundary.
    drop(session);
    let text = recognize(&models, &selected, &pcm)?;
    let final_text = text.trim().as_bytes();
    if committed.is_empty() {
        packet(&mut out, b'C', final_text)?;
    } else if committed.as_bytes() != final_text {
        packet(&mut out, b'R', final_text)?;
    }
    packet(&mut out, b'D', final_text)?;
    ack(&mut out)
}

fn run() -> Result<()> {
    // SAFETY: process-local failsafe, including a stalled input pipe.
    unsafe { alarm(90); }
    let vad = asset("silero_vad.onnx")?;
    let args = env::args().collect::<Vec<_>>();
    if args.len() != 3 { return Err(INVALID); }
    match args[1].as_str() {
        "check" => {
            identifier(&vad)?;
            load("en", &vad)?;
            load("zh", &vad)?;
            Ok(())
        }
        "file" => file(&args[2], &vad),
        "live" => live(&args[2], &vad),
        _ => Err(INVALID),
    }
}

fn main() {
    if let Err(code) = run() { process::exit(code); }
}
