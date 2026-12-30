// Included in TinyASR's file module by live.patch. A single Transcription
// owns the VAD, turn boundaries, full-context beam search and paragraph
// formatter. The causal model only supplies provisional words between cuts.
// All of this state belongs to one request.

struct Ahead {
    audio: Vec<f32>,
    tokens: Vec<Token>,
}

impl Ahead {
    fn matches(&self, actual: &[f32]) -> bool {
        self.audio.len() == actual.len()
            && self.audio.iter().zip(actual).all(|(x, y)| x.to_bits() == y.to_bits())
    }
}

struct Preview<'m> {
    stream: crate::model::Stream<'m>,
    tail: Vec<Token>,
    events: Vec<crate::Event>,
    ahead: Option<Ahead>,
    changed: bool,
    blank: bool,
    done: bool,
}

// Only the text and joins cross the pipe. Final timestamps come from the
// normal lookahead and spans path, even if a preview was already shown.
fn display(m: &Models, lang: usize, ws: Vec<W>) -> Vec<Word> {
    let info = &m.asr.langs[lang];
    units(ws, info.units).into_iter().map(|w| Word {
        text: show_quotes(w.w, info),
        start: w.t as f32,
        end: w.te as f32,
        join: w.join,
    }).collect()
}

impl Preview<'_> {
    fn feed(&mut self, m: &Models, pcm: &[f32]) {
        let new = m.with_threads(|| self.stream.accept(pcm));
        self.changed |= !new.is_empty();
        self.tail.extend(new);
    }

    fn pause(&mut self, frame: usize, p: f32) {
        if !self.done {
            self.events.push(crate::Event::Eou { at: frame as f32 * FR as f32 / SR as f32, p });
        }
    }

    fn commit(&mut self, ws: &[W], m: &Models, lang: usize) {
        if !self.done {
            self.events.push(crate::Event::Commit(display(m, lang, ws.to_vec())));
            self.changed = true;
        }
    }
}

impl<'m> Transcription<'m> {
    pub fn enable_preview(&mut self) {
        self.live = Some(Preview {
            stream: self.m.asr.stream(self.lang),
            tail: Vec::new(),
            events: Vec::new(),
            ahead: None,
            changed: false,
            blank: true,
            done: false,
        });
    }

    // After push and all available iterator pieces. Token frames use the
    // same absolute clock as the file decoder, even over long utterances.
    pub fn updates(&mut self) -> Vec<crate::Event> {
        let Some(v) = &mut self.live else { return Vec::new() };
        let mut events = core::mem::take(&mut v.events);
        let mut ws = if v.changed {
            v.changed = false;
            v.tail.retain(|t| t.frame as usize >= self.open0);
            words(&self.m.asr.pieces, &v.tail, 0.0)
        } else {
            Vec::new()
        };

        // Fast speech can leave the causal model blank. Try one greedy
        // preview after 1.2 s, with at least 320 ms of detected voice.
        if ws.is_empty() && v.blank && self.open0 == 0 && self.vf.len() >= 30
            && self.vf.iter().filter(|&&x| x).take(8).count() == 8
        {
            v.blank = false;
            let (x, _) = compress(&self.audio, &self.vf, 0);
            let tk = self.m.with_threads(|| self.m.asr.full(&x, self.lang, 1, true, None));
            ws = words(&self.m.asr.pieces, &tk, 0.0);
        }
        if let Some(first) = ws.first_mut() {
            v.blank = false;
            if self.ended {
                first.w = cap(&first.w);
            }
            events.push(crate::Event::Partial { open: Vec::new(), tail: display(self.m, self.lang, ws) });
        }
        events
    }


    fn last_turn(&self, end: usize, quiet: usize) -> Vec<f32> {
        let from = self.open0.max(end.saturating_sub(750));
        let mut turn = self.audio_slice(from, end).to_vec();
        turn.resize(turn.len() + (PAD as usize - quiet.min(PAD as usize)) * FR as usize, 0.0);
        turn
    }

    fn decode_piece(&self, x: &[f32], end: usize, quiet: usize, last: bool) -> (Vec<Token>, Option<f32>) {
        let (m, lang) = (self.m, self.lang);
        let beam = || m.asr.full(x, lang, self.beam, false, self.ctx_graph.as_ref());
        // At EOF the turn score and beam search read differently padded
        // audio. They cannot share an encoding. Use one short-lived thread
        // only for direct, short endings, bounding simultaneous scratch.
        // If beam search writes its own punctuation, the score is unused.
        if !last || !m.asr.has_head() || self.ctx != 0 || quiet >= 40
            || end.saturating_sub(self.open0) > (10 * SR / FR) as usize
        {
            return (beam(), None);
        }
        let turn = self.last_turn(end, quiet);
        std::thread::scope(|scope| {
            let score = std::thread::Builder::new().spawn_scoped(scope, || {
                m.with_threads(|| m.eou(&turn, lang))
            });
            let tk = beam();
            // If thread creation failed the caller computes it on demand.
            (tk, score.ok().and_then(|h| h.join().unwrap()))
        })
    }

    fn prepare_pause(&mut self, b: usize, quiet: usize) {
        let Some(v) = &mut self.live else { return };
        if quiet == 0 {
            v.ahead = None;
        }
        // compress() reduces long pauses to the first and last 20 frames.
        // For a muted mic, the encoder input can stop changing before the
        // VAD reaches its 75-frame cut. Only speculate once per such pause.
        if v.ahead.is_some() || quiet < 40 || self.ctx_graph.is_some() {
            return;
        }
        if self.audio_slice(b - 20, b).iter().any(|x| x.to_bits() != 0) {
            return;
        }
        let a = self.open0.saturating_sub(self.ctx).max(self.base_frame);
        let (audio, _) = compress(self.audio_slice(a, b), self.vf_slice(a, b), a as i64);
        let tokens = self.m.asr.full(&audio, self.lang, self.beam, false, None);
        // Never reuse timestamps or text. Recompute the frame map at the
        // actual cut, then reuse raw tokens only for bit-identical input.
        self.live.as_mut().unwrap().ahead = Some(Ahead { audio, tokens });
    }
}
