// Submodule of the pinned kernels.rs. A failed capability or shape check
// leaves the entire product to TinyASR, which also handles trailing columns.
use super::{Lay, Packed, Quant};
use std::sync::OnceLock;

unsafe extern "C" {
    fn peregrine_sme_available() -> i32;
    fn peregrine_sme_f32(
        a: *const f32, panels: *const f32, bias: *const f32, out: *mut f32,
        rows: i32, columns: i32, k: i32,
    ) -> i32;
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

pub(super) fn floating(a: &[f32], b: &Packed, bias: Option<&[f32]>, out: &mut [f32]) -> bool {
    const { assert!(super::NR == 16) };
    let (n, k) = (b.n, b.k);
    if !(1..=1024).contains(&k) || !(16..=16384).contains(&n)
        || !(8..=8192).contains(&(a.len() / k)) || !available()
    {
        return false;
    }
    let rows = a.len() / k;
    // The last panel is padded in Packed, but both bias and destination
    // are exactly n wide. Only the active lanes of either are accessed.
    assert!(a.len() == rows * k && b.data.len() >= n.div_ceil(16) * 16 * k);
    assert!(out.len() >= rows * n && bias.is_none_or(|v| v.len() >= n));
    let offset = bias.map_or(core::ptr::null(), |v| v.as_ptr());
    unsafe {
        peregrine_sme_f32(a.as_ptr(), b.data.as_ptr(), offset, out.as_mut_ptr(),
                          rows as i32, n as i32, k as i32) != 0
    }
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

// In the test build the ordinary kernels stay unmodified. Run the accelerator explicitly
// next to it, including guard columns outside each requested panel range.
#[test]
fn exact_f32() {
    if !available() { return; }
    let values = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| (((i * seed + i / 7) % 257) as f32 - 127.0) * 0.00271).collect()
    };
    for (n, k) in [(15, 7), (16, 1), (37, 83), (64, 201), (49, 1024), (17, 1025)] {
        let weight = Packed::from_rows(&values(n * k, 41), n, k);
        let offsets = values(n, 19);
        for m in [1, 7, 8, 15, 16, 33] {
            let x = values(m * k, 73);
            for bias in [None, Some(offsets.as_slice())] {
                let expected = super::gemm(&x, m, &weight, bias);
                let mut got = vec![31.0; m * n + 8];
                let done = floating(&x, &weight, bias, &mut got);
                assert_eq!(done, m >= 8 && n >= 16 && k <= 1024);
                if done {
                    for (a, b) in expected.iter().zip(&got) {
                        assert_eq!(a.to_bits(), b.to_bits(), "m={m} n={n} k={k}");
                    }
                }
                assert!(got[if done { m * n } else { 0 }..].iter().all(|&x| x == 31.0));
            }
        }
    }
}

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
