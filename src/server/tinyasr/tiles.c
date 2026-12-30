// Apple CPU matrix extension for TinyASR's existing panel layouts.
#include <arm_sme.h>
#include <stdint.h>
#include <sys/sysctl.h>

int peregrine_sme_available(void) {
    int enabled = 0;
    size_t size = sizeof(enabled);
    return sysctlbyname("hw.optional.arm.FEAT_SME", &enabled, &size, NULL, 0) == 0 &&
           size == sizeof(enabled) && enabled == 1;
}

// Both recognizers and the language detector already store these weights
// in panels of 16 columns. Seed each row with its bias, then accumulate
// exactly one FMA per input in the same order as the scalar/NEON code.
__arm_locally_streaming __arm_new("za")
int peregrine_sme_f32(const float *a, const float *panels, const float *bias,
                      float *out, int m, int n, int k) {
    if (svcntw() != 16 || k > 1024) return 0;
    _Alignas(64) float packed[16 * 1024];
    svbool_t all = svptrue_b32();
    for (int i = 0; i < m; i += 16) {
        int rows = m - i < 16 ? m - i : 16;
        for (int x = 0; x < k; x += 16) {
            svbool_t valid = svwhilelt_b32_s32(x, k);
            for (int r = 0; r < 16; ++r)
                svld1_hor_za32(3, r, valid, a + (i + (r < rows ? r : 0)) * k + x);
            for (int z = 0; z < 16 && z < k - x; ++z)
                svst1_ver_za32(3, z, all, packed + (x + z) * 16);
        }
        for (int j = 0; j < n; j += 16) {
            svbool_t valid = svwhilelt_b32_s32(j, n);
            if (bias) {
                for (int r = 0; r < rows; ++r)
                    svld1_hor_za32(0, r, valid, bias + j);
            } else {
                svzero_za();
            }
            const float *w = panels + j * k;
            for (int z = 0; z < k; ++z)
                svmopa_za32_f32_m(0, all, all, svld1_f32(all, packed + z * 16), svld1_f32(all, w + z * 16));
            for (int r = 0; r < rows; ++r)
                svst1_hor_za32(0, r, valid, out + (i + r) * n + j);
        }
    }
    return 1;
}

// Dot4 handles pairs of complete panels. Group boundaries, scale products,
// accumulation order and separate bias addition match the NEON kernel.
// SVE vectors are sizeless. Keep one vector of 16 outputs per row in
// registers across groups. The low/high nibbles in a 4-bit panel are the
// first/second four coefficients, each used as a signed byte times 16.
#define ROWS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
#define DECL(r) svfloat32_t sum##r = svdup_f32(0);
#define ACC(r) if ((r) < rows) { \
    svint32_t dot = svread_hor_za32_s32_m(svdup_n_s32(0), all, 0, (r)); \
    svfloat32_t scale = svmul_n_f32_x(all, weight_scale, sa[(r) * groups + c]); \
    sum##r = svmla_f32_x(all, sum##r, svcvt_f32_s32_x(all, dot), scale); \
}
#define STORE(r) if ((r) < rows) \
    svst1_f32(all, out + (r) * stride + j, svadd_f32_x(all, sum##r, offset));

__arm_locally_streaming __arm_new("za")
int peregrine_sme_dot4(const int8_t *q, const int8_t *w, const float *scales,
                       const float *sw, const float *bias, float *dest,
                       int m, int n, int k, int g, int stride, int int4) {
    if (svcntw() != 16 || k > 3072) return 0;
    _Alignas(64) int8_t packed[16 * 3072];
    svbool_t all = svptrue_b8();
    svbool_t half = svwhilelt_b8_s32(0, 32);
    svbool_t eight = svwhilelt_b32_s32(0, 8);
    const int groups = k / g;
    const int panel = k * (int4 ? 4 : 8);

    for (int i = 0; i < m; i += 16) {
        int rows = m - i < 16 ? m - i : 16;
        const float *sa = scales + i * groups;
        float *out = dest + i * stride;

        // Transpose the existing quantized rows in groups of four bytes.
        // Pad a partial tile with row 0. Only real rows are scaled/stored.
        for (int x = 0; x < k; x += 64) {
            svbool_t valid = svwhilelt_b32_s32(x / 4, k / 4);
            for (int r = 0; r < 16; ++r)
                svld1_hor_za32(3, r, valid, q + (i + (r < rows ? r : 0)) * k + x);
            int lanes = (k - x < 64 ? k - x : 64) / 4;
            for (int z = 0; z < lanes; ++z)
                svst1_ver_za32(3, z, all, packed + x * 16 + z * 64);
        }

        for (int j = 0; j < n; j += 16) {
            ROWS(DECL)
            const int8_t *w0 = w + j / 8 * panel;
            const int8_t *w1 = w0 + panel;
            const float *s0 = sw + j * groups;
            const float *s1 = s0 + 8 * groups;
            const int8_t *a = packed;
            for (int c = 0; c < groups; ++c) {
                svzero_za();
                if (int4) {
                    for (int z = 0; z < g; z += 8) {
                        svint8_t v = svsplice_s8(half, svld1_s8(half, w0), svld1_s8(half, w1));
                        svmopa_za32_s8_m(0, all, all, svld1_s8(all, a), svlsl_n_s8_x(all, v, 4));
                        svmopa_za32_s8_m(0, all, all, svld1_s8(all, a + 64), svand_n_s8_x(all, v, -16));
                        w0 += 32;
                        w1 += 32;
                        a += 128;
                    }
                } else {
                    for (int z = 0; z < g; z += 4) {
                        svint8_t v = svsplice_s8(half, svld1_s8(half, w0), svld1_s8(half, w1));
                        svmopa_za32_s8_m(0, all, all, svld1_s8(all, a), v);
                        w0 += 32;
                        w1 += 32;
                        a += 64;
                    }
                }
                svfloat32_t weight_scale = svsplice_f32(eight, svld1_f32(eight, s0 + c * 8),
                                                         svld1_f32(eight, s1 + c * 8));
                ROWS(ACC)
            }
            svfloat32_t offset = svld1_f32(all, bias + j);
            ROWS(STORE)
        }
    }
    return 1;
}
