// Private addition to the pinned Zipformer model. Streaming and file mode
// use different attention masks. Share only the local convolution output
// immediately before the first attention stack, within this recording.
use super::{C3, FW, Fbank, Model, Stream, add, give};
use alloc::vec::Vec;

const BAND: usize = 192;

// Each 50 Hz row i sees mel frames 2i..=2i+8 through the three convolutions,
// extended by three rows either side for ConvNeXt. Frame j reads samples
// [160j-120, 160j+280). The combined interval is [320i-1080, 320i+2520).
// Exclude four rows on a shifted left boundary and eight on the right.
// At the original start both paths have exactly the same mirrored samples
// and zero padding. Never reuse a row beyond the first changed sample.
fn shared<'a>(audio: &[f32], stream: &'a Stream<'_>, first: usize, raw: &[f32], width: usize)
    -> (usize, &'a [f32])
{
    let common = audio.iter().zip(raw).take_while(|(a, b)| a.to_bits() == b.to_bits()).count();
    let offset = first * 2; // global 40 ms frames to global 20 ms rows
    let from = if first == 0 { 0 } else { 4 };
    let to = (common / 320).saturating_sub(8)
        .min((stream.front.len() / width).saturating_sub(offset));
    if to <= from + 12 {
        return (0, &[]);
    }
    (from, &stream.front[(offset + from) * width..(offset + to) * width])
}

impl Model {
    pub(crate) fn encode_piece(
        &self, audio: &[f32], lang: usize, source: Option<(&Stream<'_>, usize, &[f32])>,
    ) -> Option<(Vec<f32>, usize)> {
        let frames = Fbank::num_frames(audio.len());
        if frames < 16 || self.zap.is_some() {
            return self.encode_audio(audio, lang);
        }
        let emb = self.embed.as_ref()?;
        let lv = &self.lang_vec[lang];
        let total = (frames - 7) / 2;
        let (start, prefix) = source.map_or((0, &[][..]), |(stream, first, raw)| {
            shared(audio, stream, first, raw, lv.len())
        });
        if prefix.is_empty() && total <= BAND {
            return self.encode_audio(audio, lang);
        }

        // Bound the 19 x 128 intermediates even for a long unbroken piece.
        // Each missing band has three context rows on both sides, clipped
        // at the actual piece edges. Fbank sees the whole piece for correct
        // endpoint reflection. Neither the bias norm nor the language
        // vector mixes rows.
        let fb = Fbank::new();
        let mut merged = Vec::with_capacity(total * lv.len());
        let fill = |lo: usize, hi: usize, out: &mut Vec<f32>| {
            for i in (lo..hi).step_by(BAND) {
                let j = hi.min(i + BAND);
                let a = i.saturating_sub(3);
                let b = total.min(j + 3);
                let f = fb.frames(audio, a * 2, b * 2 + 7);
                let (rows, count) = emb.convs(&f, 2 * (b - a) + 7, 3);
                assert_eq!(count, b - a);
                let part = emb.convnext(&rows[(i - a) * FW * C3..], j - i + 6);
                give(rows);
                let mut e = emb.finish(&part, j - i);
                give(part);
                for row in e.chunks_exact_mut(lv.len()) { add(row, lv); }
                out.extend_from_slice(&e);
                give(e);
            }
        };
        fill(0, start, &mut merged);
        merged.extend_from_slice(prefix);
        fill(start + prefix.len() / lv.len(), total, &mut merged);
        assert_eq!(merged.len(), total * lv.len());
        Some(self.encode(merged, total, None, &[]))
    }
}

// check-tinyasr --tiles supplies one verified model on stdin per run.
#[test]
fn exact_front() {
    use std::io::Read;
    let mut weights = Vec::new();
    std::io::stdin().take(64 << 20).read_to_end(&mut weights).unwrap();
    let m = Model::from_bytes(&weights).unwrap();
    drop(weights);
    let pcm: Vec<f32> = (0..90_000u32).map(|i| {
        let v = i.wrapping_mul(79_217_983) ^ (i >> 3);
        (v as i16) as f32 / 32768.0
    }).collect();
    let mut stream = m.stream(0);
    for part in pcm.chunks(1377) { stream.accept(part); }
    // Around the band boundary, start in the middle of a word, change
    // one sample in the shared interval, or replace its tail with padding.
    for (first, length, cut) in [(0, 62559, None), (0, 62881, None),
                                 (13, 71579, Some(39123)), (31, 60120, None)] {
        let raw = &pcm[first * 640..];
        let mut x = raw[..length].to_vec();
        if let Some(i) = cut { x[i] += 0.5; }
        if first == 31 { x[length - 5201..].fill(0.0); }
        let (start, reuse) = shared(&x, &stream, first, raw, m.lang_vec[0].len());
        assert_eq!(start, if first == 0 { 0 } else { 4 });
        assert!(!reuse.is_empty());
        let (reference, frames) = m.encode_audio(&x, 0).unwrap();
        for src in [None, Some((&stream, first, raw))] {
            let (actual, size) = m.encode_piece(&x, 0, src).unwrap();
            assert_eq!((size, actual.len()), (frames, reference.len()));
            for (i, (a, b)) in actual.iter().zip(&reference).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "start={first} samples={length} index={i}");
            }
        }
    }
}
