// Submodule of the pinned kernels.rs. A failed capability or shape check
// leaves the entire product to TinyASR, which also handles trailing columns.
use super::{Lay, Quant};
use std::sync::OnceLock;

unsafe extern "C" {
    fn peregrine_sme_available() -> i32;
    fn peregrine_sme_dot4(
        q: *const i8, w: *const u8, sa: *const f32, sw: *const f32,
        bias: *const f32, out: *mut f32, rows: i32, columns: i32,
        k: i32, group: i32, stride: i32, int4: i32,
    ) -> i32;
}

fn available() -> bool {
    static SME: OnceLock<bool> = OnceLock::new();
    // The query itself uses the base ISA. Streaming mode requires SME.
    *SME.get_or_init(|| unsafe { peregrine_sme_available() != 0 })
}

impl Quant {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sme_prefix(
        &self, q: &[i8], sa: &[f32], rows: usize, jp0: usize, jp1: usize,
        bias: &[f32], out: &mut [f32], c0: usize, stride: usize,
    ) -> usize {
        let (n, k, g) = (self.n, self.k, self.group);
        if !(4..=64).contains(&rows) || !(1..=3072).contains(&k) || n > 65535
            || stride > 65535 || self.lay != Lay::Dot4 || g == 0 || g % 16 != 0
            || k % g != 0 || !available()
        {
            return jp0;
        }
        let pairs = jp1.min(n / 8).saturating_sub(jp0) / 2;
        if pairs == 0 { return jp0; }
        let (first, cols, ng) = (jp0 * 8, pairs * 16, k / g);
        if first < c0 || first - c0 + cols > stride { return jp0; }
        let dst = first - c0;
        let bytes = if self.int4 { k / 2 } else { k };

        // All products fit signed 32 bits under the bounds above. The C
        // kernel reads exactly the active codes, scales and panel pairs.
        assert!(q.len() >= rows * k && sa.len() >= rows * ng);
        assert!(self.w.len() >= (first + cols) * bytes && self.s.len() >= (first + cols) * ng);
        assert!(bias.len() >= first + cols && out.len() >= (rows - 1) * stride + dst + cols);
        let ok = unsafe {
            peregrine_sme_dot4(
                q.as_ptr(), self.w[first * bytes..].as_ptr(), sa.as_ptr(),
                self.s[first * ng..].as_ptr(), bias[first..].as_ptr(), out[dst..].as_mut_ptr(),
                rows as i32, cols as i32, k as i32, g as i32, stride as i32, self.int4 as i32,
            )
        };
        if ok == 0 { jp0 } else { jp0 + pairs * 2 }
    }
}

// In the test build block4 stays unmodified. Run the accelerator explicitly
// next to it, including guard columns outside each requested panel range.
#[cfg(test)]
#[test]
fn exact_dot4() {
    if !available() {
        eprintln!("SME unavailable, using TinyASR's native CPU kernels");
        return;
    }
    for (k, g, int4) in [(48, 16, true), (384, 64, true), (512, 512, false),
                         (288, 288, false), (2432, 2432, false)] {
        let weight = Quant::with_layout(
            55, k, g, int4, Lay::Dot4,
            |j, z| {
                let bits = (j * 187 + z * 389 + z / 3) as u8;
                if int4 { (bits & 15) as i8 - 8 } else { bits as i8 }
            },
            |j, z| (1 + j + z * 25) as f32 * 0.000071,
        );
        let bias: Vec<f32> = (0..55).map(|x| x as f32 * -0.000274).collect();
        for m in [1, 3, 4, 8, 15, 16, 17, 25, 32] {
            let q: Vec<i8> = (0..m * k).map(|x| (x * 87 + x / 19) as i8).collect();
            let sa: Vec<f32> = (0..m * k / g).map(|x| (1 + x) as f32 * 0.000059).collect();
            for (first, stop, c0) in [(0, 7, 0), (1, 5, 8), (3, 6, 0)] {
                let mut expected = vec![19.5; m * 59];
                let mut got = expected.clone();
                weight.block4(&q, &sa, m, first, stop, &bias, &mut expected, c0, 59);
                let tail = weight.sme_prefix(&q, &sa, m, first, stop, &bias, &mut got, c0, 59);
                assert_eq!(tail > first, m >= 4);
                weight.block4(&q, &sa, m, tail, stop, &bias, &mut got, c0, 59);
                for (i, (a, b)) in expected.iter().zip(got).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "m={m} k={k} g={g} index={i}");
                }
            }
        }
    }
}
