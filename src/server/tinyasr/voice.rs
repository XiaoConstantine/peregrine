// Non-recurrent work for multiple complete Silero chunks. The 64 samples
// of left context are input samples, independent of the LSTM output.
use super::{CHUNK, CTX, H, Vad, VadState, gemm, im2col};
use alloc::vec::Vec;

impl Vad {
    pub(crate) fn append_scores(&self, state: &mut VadState, pcm: &[f32], scores: &mut Vec<f32>) {
        for block in pcm.chunks(32 * CHUNK) {
            let count = block.len() / CHUNK;
            if count < 8 {
                for chunk in block.chunks_exact(CHUNK) {
                    scores.push(self.chunk(state, chunk));
                }
                continue;
            }

            // Preserve reflection at each chunk boundary. Each chunk has
            // four 256-sample windows with a 128-sample hop.
            let mut frames = Vec::with_capacity(count * 4 * 256);
            let n = CTX + CHUNK;
            let mut a = [0.0; CTX + CHUNK + 64];
            for x in block.chunks_exact(CHUNK) {
                a[..CTX].copy_from_slice(&state.ctx);
                a[CTX..n].copy_from_slice(x);
                for j in 0..64 { a[n + j] = a[n - 2 - j]; }
                state.ctx.copy_from_slice(&x[CHUNK - CTX..]);
                for j in 0..4 { frames.extend_from_slice(&a[j * 128..j * 128 + 256]); }
            }
            let spec = gemm(&frames, count * 4, &self.basis, None);
            let mut h: Vec<f32> = spec.chunks_exact(258).flat_map(|r| {
                (0..129).map(move |k| (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt())
            }).collect();
            let (mut t, mut channels) = (4, 129);
            for conv in &self.convs {
                let rows = (t - 1) / conv.stride + 1;
                let mut cols = Vec::with_capacity(count * rows * channels * 3);
                for part in h.chunks_exact(t * channels) {
                    // Pad each chunk independently before joining rows.
                    cols.extend(im2col(part, t, channels, rows, conv.stride));
                }
                h = gemm(&cols, count * rows, &conv.w, Some(&conv.b));
                h.iter_mut().for_each(|v| *v = v.max(0.0));
                (t, channels) = (rows, conv.w.n);
            }
            assert_eq!(h.len(), count * H);
            let input = gemm(&h, count, &self.w_ih, Some(&self.b));
            for gates in input.chunks_exact(4 * H) {
                scores.push(self.recurrent(state, gates));
            }
        }
    }
}

#[test]
fn exact_voice() {
    use std::io::Read;
    let mut weights = Vec::new();
    std::io::stdin().take(8 << 20).read_to_end(&mut weights).unwrap();
    let vad = Vad::from_onnx(&weights).unwrap();
    let mut reference = VadState::new();
    let mut batched = VadState::new();
    let mut scores = Vec::new();
    for count in [1, 7, 8, 31, 32, 33, 63] {
        let mut input: Vec<_> = (0..CHUNK * count + 13).map(|i| {
            (i.wrapping_mul(17_591) as i16) as f32 / 32768.0
        }).collect();
        input[100..379].fill(0.0);
        let old = scores.len();
        vad.append_scores(&mut batched, &input, &mut scores);
        assert_eq!(scores.len(), old + count);
        for (i, piece) in input.chunks_exact(CHUNK).enumerate() {
            assert_eq!(vad.chunk(&mut reference, piece).to_bits(), scores[old + i].to_bits());
        }
        for (a, b) in [(&reference.h, &batched.h), (&reference.c, &batched.c),
                       (&reference.ctx, &batched.ctx)] {
            for (x, y) in a.iter().zip(b) { assert_eq!(x.to_bits(), y.to_bits()); }
        }
    }
}
