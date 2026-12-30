//! One isolated CPU helper. Only immutable models survive a request.
//! No network, audio device or client-supplied file paths.
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::{env, fs, path::PathBuf, process};
use tinyasr::{Event, Files, Models, Transcription, Word, lid};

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

// Check identity before reusing a *parsed* model. Any asset change drops
// the bank. Never pass new bytes to a parser on the strength of a stat.
#[derive(PartialEq)]
struct Stamp(u64, u64, u64, i64, i64, i64, i64);

fn stamp(m: &fs::Metadata) -> Stamp {
    Stamp(m.dev(), m.ino(), m.len(), m.ctime(), m.ctime_nsec(), m.mtime(), m.mtime_nsec())
}

type Assets = Vec<(PathBuf, Stamp)>;

fn asset(assets: &mut Assets, name: &str) -> Result<Vec<u8>> {
    let &(_, size, expected) = MODELS.iter().find(|a| a.0 == name).ok_or(UNAVAILABLE)?;
    let path = env::current_exe().map_err(|_| UNAVAILABLE)?.with_file_name(name);
    let file = fs::OpenOptions::new().read(true)
        .custom_flags(0x100 | 0x04) // Darwin O_NOFOLLOW | O_NONBLOCK
        .open(&path).map_err(|_| UNAVAILABLE)?;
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
    assets.push((path, stamp(&meta)));
    Ok(data)
}

// The VAD state, language choice, audio, decoding and text are local to
// file() or live(). Only the verified, read-only weights are shared.
struct Bank {
    assets: Assets,
    vad: Vec<u8>,
    id: Option<lid::Model>,
    en: Option<Models>,
    zh: Option<Models>,
}

impl Bank {
    fn new() -> Result<Self> {
        let mut assets = Vec::new();
        let vad = asset(&mut assets, "silero_vad.onnx")?;
        Ok(Self { assets, vad, en: None, zh: None, id: None })
    }

    fn current(&self) -> bool {
        self.assets.iter().all(|(path, old)| {
            fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && stamp(&m) == *old)
        })
    }

    fn check(&mut self) -> Result<()> {
        self.identifier()?;
        self.model("en")?;
        self.model("zh")?;
        Ok(())
    }

    fn identifier(&mut self) -> Result<&lid::Model> {
        if self.id.is_none() {
            let bytes = asset(&mut self.assets, "tinylid.bin")?;
            let mut model = lid::Model::from_bytes(&bytes).map_err(|_| UNAVAILABLE)?;
            model.set_vad(&self.vad).map_err(|_| UNAVAILABLE)?;
            self.id = Some(model);
        }
        self.id.as_ref().ok_or(UNAVAILABLE)
    }

    fn model(&mut self, language: &str) -> Result<&Models> {
        let (slot, path) = match language {
            "en" => (&mut self.en, "en-es-it-pt.tzf"),
            "zh" | "zh-Hant" => (&mut self.zh, "zh.tzf"),
            _ => return Err(UNAVAILABLE),
        };
        if slot.is_none() {
            let asr = asset(&mut self.assets, path)?;
            let mut model = Models::load(Files { asr: &asr, vad: &self.vad }).map_err(|_| UNAVAILABLE)?;
            drop(asr);
            model.set_para(Some(&asset(&mut self.assets, "tinypar.tpar")?)).map_err(|_| UNAVAILABLE)?;
            let codes = model.langs();
            // TinyASR maps a bare "zh" to its first variant. Pin that default.
            if (language == "en" && !codes.contains(&"en"))
                || (language != "en" && codes != ["zh-Hans", "zh-Hant"])
            {
                return Err(UNAVAILABLE);
            }
            *slot = Some(model);
        }
        slot.as_ref().ok_or(UNAVAILABLE)
    }
}

fn append(text: &mut String, words: Vec<Word>) -> Result<()> {
    for word in words {
        if !word.join && !text.is_empty() { text.push(' '); }
        text.push_str(&word.text);
        if text.len() > MAX_TEXT { return Err(TOO_LONG); }
    }
    Ok(())
}

fn file(bank: &mut Bank, lang: &str, bytes: &[u8], pcm16: bool, out: &mut impl Write) -> Result<()> {
    let mut pcm = Vec::new();
    if pcm16 {
        signed_pcm(&mut pcm, bytes);
    } else {
        pcm.reserve(bytes.len() / 4);
        for b in bytes.chunks_exact(4) {
            let x = f32::from_le_bytes(b.try_into().unwrap());
            if !x.is_finite() { return Err(INVALID); }
            pcm.push(x.clamp(-1.0, 1.0));
        }
    }
    let mut prefix = lid::VoicePrefix::default();
    let selected;
    let lang = if lang == "auto" {
        selected = bank.identifier()?.detect_prefix(&pcm, &["en", "zh"], &mut prefix).ok_or(NO_SPEECH)?.0;
        &selected
    } else { lang };
    let mut job = Transcription::new(bank.model(lang)?, lang, tinyasr::DEFAULT_BEAM).map_err(|_| FAILED)?;
    job.use_prefix(prefix, &pcm);
    let text = recognize(job, &pcm)?;
    let body = format!("{lang}\n{}", text.trim());
    out.write_all(&(body.len() as u32).to_le_bytes())
        .and_then(|_| out.write_all(body.as_bytes())).map_err(|_| FAILED)
}

fn signed_pcm(pcm: &mut Vec<f32>, bytes: &[u8]) {
    pcm.extend(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0));
}

fn recognize(mut job: Transcription<'_>, pcm: &[f32]) -> Result<String> {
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

fn events(out: &mut impl Write, committed: &mut String, updates: Vec<Event>) -> Result<()> {
    for event in updates {
        match event {
            Event::Commit(words) => {
                append(committed, words)?;
                packet(out, b'C', committed.as_bytes())?;
            }
            Event::Replace(words) => {
                committed.clear();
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
    signed_pcm(pcm, &data[..n]);
    Ok(false)
}

fn live(bank: &mut Bank, lang: &str, mut input: impl Read, mut out: impl Write) -> Result<()> {
    let mut total = 0;
    let mut pcm = Vec::with_capacity(2 * RATE);
    let mut end;
    let mut prefix = lid::VoicePrefix::default();
    let mut selected = lang.to_owned();
    if lang == "auto" {
        // Lock on one confident prediction or two consistent ones. Keep
        // buffering the onset through ambiguity or leading silence.
        let id = bank.identifier()?;
        let mut next = RATE * 16 / 25; // 640 ms
        let mut likely = None;
        loop {
            end = chunk(&mut input, &mut total, &mut pcm)?;
            if end || total >= next {
                // Only the growing onset has a common origin with the
                // file decoder. A sliding language window starts fresh.
                let prediction = if total <= 3 * RATE {
                    id.detect_prefix(&pcm, &["en", "zh"], &mut prefix)
                } else {
                    id.detect(&pcm[total - 3 * RATE..], &["en", "zh"])
                };
                if let Some((code, p)) = prediction {
                    if end || total >= 2 * RATE || p >= 0.80
                        || (p >= 0.40 && likely.as_ref() == Some(&code))
                    {
                        selected = code;
                        break;
                    }
                    likely = (p >= 0.40).then_some(code);
                }
                if end { return Err(NO_SPEECH); }
                next = if total < RATE { RATE } else if total < 2 * RATE { 2 * RATE } else { total + RATE };
            }
            ack(&mut out)?;
        }
    } else {
        end = chunk(&mut input, &mut total, &mut pcm)?;
    }

    let models = bank.model(&selected)?;
    let mut job = Transcription::new(models, &selected, tinyasr::DEFAULT_BEAM).map_err(|_| FAILED)?;
    job.use_prefix(prefix, &pcm);
    packet(&mut out, b'L', selected.as_bytes())?;
    let mut text = String::new();
    let mut committed = String::new();
    if !end { job.enable_preview(); }
    while !end {
        // Pull every available file-mode piece as audio arrives. Only
        // confirmed cuts advance this decoder. Previews can be revised.
        for part in pcm.chunks(RATE / 2) {
            job.push(part);
            for words in job.by_ref() { append(&mut text, words)?; }
        }
        events(&mut out, &mut committed, job.updates())?;
        pcm.clear();
        ack(&mut out)?;
        end = chunk(&mut input, &mut total, &mut pcm)?;
    }
    // A very short utterance may have ended during language selection.
    job.push(&pcm);
    job.finish();
    for words in job { append(&mut text, words)?; }
    if text.trim().is_empty() { return Err(NO_SPEECH); }
    let final_text = text.trim().as_bytes();
    if committed.is_empty() {
        packet(&mut out, b'C', final_text)?;
    } else if committed.as_bytes() != final_text {
        packet(&mut out, b'R', final_text)?;
    }
    packet(&mut out, b'D', final_text)
}

fn serve() -> Result<()> {
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut cached: Option<Bank> = None;
    loop {
        // The parent owns and reaps idle workers. Arm a fresh per-request
        // failsafe once the first byte arrives, even for a stalled pipe.
        unsafe { alarm(0); }
        let mut header = [0u8; 6];
        if input.read(&mut header[..1]).map_err(|_| INVALID)? == 0 { return Ok(()); }
        unsafe { alarm(90); }
        input.read_exact(&mut header[1..]).map_err(|_| INVALID)?;
        let lang = match header[1] {
            0 => "auto", 1 => "en", 2 => "zh", 3 => "zh-Hant", _ => return Err(INVALID),
        };
        let n = u32::from_le_bytes(header[2..].try_into().unwrap()) as usize;
        if cached.as_ref().is_some_and(|b| !b.current()) { cached = None; }
        if cached.is_none() { cached = Some(Bank::new()?); }
        let bank = cached.as_mut().ok_or(UNAVAILABLE)?;
        match header[0] {
            b'C' if n == 0 => bank.check()?,
            b'L' if n == 0 => live(bank, lang, &mut input, &mut out)?,
            b'S' | b'F' => {
                let stride = if header[0] == b'S' { 2 } else { 4 };
                if n > SAMPLES * stride { return Err(TOO_LONG); }
                if n == 0 || n % stride != 0 { return Err(INVALID); }
                let mut bytes = vec![0u8; n];
                input.read_exact(&mut bytes).map_err(|_| INVALID)?;
                file(bank, lang, &bytes, stride == 2, &mut out)?;
            }
            _ => return Err(INVALID),
        }
        // Acknowledge only after dropping all utterance-owned state.
        ack(&mut out)?;
    }
}

fn run() -> Result<()> {
    unsafe { alarm(90); }
    match env::args().nth(1).as_deref() {
        Some("check") => Bank::new()?.check(),
        Some("serve") => serve(),
        _ => Err(INVALID),
    }
}

fn main() {
    if let Err(code) = run() { process::exit(code); }
}
