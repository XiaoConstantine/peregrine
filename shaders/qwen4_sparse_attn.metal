// mlx-lm's fused sparse prefill attention (mlx_lm/kernels/sparse_attention.py
// at 9e1accb, MIT, Copyright © 2026 Apple Inc.; see LICENSE-MLX), the
// simdgroup_matrix and tensor_ops variants as mx.fast.metal_kernel builds it for Qwen4:
// T bfloat16, R 256, RP 0, TOPK 2304, WN 8, G 8, KVH 2, SEPV, math mode
// safe. q and out use [rows, 16 heads, 256] here and [16 heads, rows, 256]
// in MLX. RP 0 leaves the rope part empty. The NAX variant unrolls four
// QK and two PV iterations per step.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma METAL fp math_mode(safe)

#define SMLA_UNROLL _Pragma("clang loop unroll(full)")
#define SMLA_CONST static constant constexpr const

// Lane layout of the fragments: a lane holds rows fm + 8 * i (i < F::kRows) and columns fn + j (j < F::kCols)
// of an F::kSize x F::kSize fragment, as value i * F::kCols + j.
template <typename F>
METAL_FUNC short2 smla_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * F::kCols;
  return short2{fn, fm};
}

// The lane's part of a 16 x COLS float32 tile (the scores s or the output o) whose rows are
// the threadgroup's heads (G used, the others padding). Each lane holds 2 rows and
// COLS / 4 columns of it:
// lane row r < 2 is head fm + 8 * r and lane column c < kCols is value c % F::kCols of
// fragment column c / F::kCols.
template <typename F, short COLS>
struct SmlaTile {
  SMLA_CONST short kM = 16 / F::kSize;  // fragments along the heads
  SMLA_CONST short kN = COLS / F::kSize;  // fragments along the columns
  SMLA_CONST short kCols = COLS / 4;  // columns per lane

  typename F::template frag<float> f[kM][kN];

  // The lane's value at its row r and column c: finds the fragment and the element within it.
  METAL_FUNC thread float& at(short r, short c) {
    thread float* v = reinterpret_cast<thread float*>(&f[r / F::kRows][c / F::kCols]);
    return v[(r % F::kRows) * F::kCols + c % F::kCols];
  }

  // The tile column (pick or latent column) that the lane's column c corresponds to.
  METAL_FUNC static short col(short c, short fn) {
    return (c / F::kCols) * F::kSize + fn + c % F::kCols;
  }
};

// One step of Q.K^T, dims c .. c + kStep: s[16 x 32] += q[16 x kStep] * k^T[kStep x 32].
template <typename F, typename T>
METAL_FUNC void smla_score_step(
    thread SmlaTile<F, 32>& s,
    const thread metal::array<const device T*, 2>& q,
    const thread metal::array<const device T*, F::kKeys>& k,
    int c) {
  vec<T, F::kQVals> qv[2];
  vec<T, F::kKVals> kv[F::kKeys];
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    SMLA_UNROLL for (short j = 0; j < F::kQVals; j++) qv[i][j] = q[i][c + j];
  }
  SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
    SMLA_UNROLL for (short j = 0; j < F::kKVals; j++) kv[n][j] = k[n][c + j];
  }
  F::score(s, qv, kv);
}

struct SmlaFrag {
  SMLA_CONST short kQKUnroll = 2;
  SMLA_CONST short kPVUnroll = 1;
  // 8x8 fragments: a lane holds row fm and columns fn, fn + 1, 2 values.
  SMLA_CONST short kSize = 8;
  SMLA_CONST short kRows = 1;
  SMLA_CONST short kCols = 2;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  SMLA_CONST short kStep = 8;
  SMLA_CONST short kKeys = 8;  // picks per lane
  SMLA_CONST short kQVals = 2;  // dims per query row
  SMLA_CONST short kKVals = 1;  // dims per pick
  // Score column (of the simdgroup's 32 picks) of the lane's pick n.
  METAL_FUNC static short key(short n, short fn, short fm) {
    return SmlaTile<SmlaFrag, 32>::col(n, fn);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fm; }

  // Latent column (in the simdgroup's slice) of lane column c of the output tile.
  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaFrag, 32>::col(c, fn);
  }

  // c[8 x 8] += a[8 x 8] * b[8 x 8].
  METAL_FUNC static void mma(
      thread frag<float>& c,
      const thread frag<float>& a,
      const thread frag<float>& b) {
    simdgroup_matrix<float, 8, 8> ma, mb, mc;
    reinterpret_cast<thread frag<float>&>(ma.thread_elements()) = a;
    reinterpret_cast<thread frag<float>&>(mb.thread_elements()) = b;
    reinterpret_cast<thread frag<float>&>(mc.thread_elements()) = c;
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    c = reinterpret_cast<thread frag<float>&>(mc.thread_elements());
  }

  // s[16 x 32] += q[16 x 8] * k^T[8 x 32]: 2 x 4 products.
  template <typename T>
  METAL_FUNC static void score(
      thread SmlaTile<SmlaFrag, 32>& s,
      const thread vec<T, 2> (&q)[2],
      const thread vec<T, 1> (&k)[8]) {
    frag<float> a[2], b[4];
    SMLA_UNROLL for (short i = 0; i < 2; i++) a[i] = frag<float>(q[i]);
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      b[n] = frag<float>(float(k[2 * n][0]), float(k[2 * n + 1][0]));
    }
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short n = 0; n < 4; n++) mma(s.f[i][n], a[i], b[n]);
    }
  }

  // o[16 x 32] += p[16 x 8] * v[8 x 32]: 2 x 4 products.
  template <typename T, short N>
  METAL_FUNC static void accumulate(
      thread frag<float> (&o)[2][N],
      short n0,
      const thread frag<float> (&p)[2],
      const thread frag<T> (&v)[4]) {
    SMLA_UNROLL for (short n = 0; n < 4; n++) {
      const frag<float> b = frag<float>(v[n]);
      SMLA_UNROLL for (short i = 0; i < 2; i++) mma(o[i][n0 + n], p[i], b);
    }
  }
};

#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct SmlaNaxFrag {
  SMLA_CONST short kQKUnroll = 4;
  SMLA_CONST short kPVUnroll = 2;
  // 16x16 fragments: a lane holds rows fm, fm + 8 and columns fn .. fn + 3, 8 values.
  SMLA_CONST short kSize = 16;
  SMLA_CONST short kRows = 2;
  SMLA_CONST short kCols = 4;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  // Q.K^T in steps of 16 dims. The lane loads dims fn .. fn + 3 of its 2 query rows and of
  // 4 picks: rows fm and fm + 8 of both 16-pick fragments.
  SMLA_CONST short kStep = 16;
  SMLA_CONST short kKeys = 4;  // picks per lane
  SMLA_CONST short kQVals = 4;  // dims per query row
  SMLA_CONST short kKVals = 4;  // dims per pick
  // Score column (of the simdgroup's 32 picks) of the lane's pick n.
  METAL_FUNC static short key(short n, short fn, short fm) {
    return (n / 2) * 16 + fm + 8 * (n % 2);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fn; }

  // Latent column (in the simdgroup's slice) of lane column c of the output tile.
  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaNaxFrag, 32>::col(c, fn);
  }

  // c[16 x 32] += a[16 x 16] * b[16 x 32]: one matmul2d by the whole simdgroup, each lane
  // passing its 8 values of every fragment. b and c come as two 16x16 fragments along the
  // columns (b0, b1 and c0, c1).
  template <bool TB, typename AT, typename BT>
  METAL_FUNC static void mma(
      thread frag<float>& c0,
      thread frag<float>& c1,
      const thread frag<AT>& a,
      const thread frag<BT>& b0,
      const thread frag<BT>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, TB, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      ca[i] = a[i];
      cb[i] = b0[i];
      cb[8 + i] = b1[i];
      cc[i] = c0[i];
      cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      c0[i] = cc[i];
      c1[i] = cc[8 + i];
    }
  }

  // s[16 x 32] += q[16 x 16] * k^T[16 x 32]: one product.
  //   s: the score tile, 16 heads x the simdgroup's 32 picks.
  //   q: dims fn .. fn + 3 of the lane's 2 query rows (heads fm, fm + 8).
  //   k: the same 4 dims of the lane's 4 picks (rows fm, fm + 8 of both pick fragments).
  template <typename T>
  METAL_FUNC static void score(
      thread SmlaTile<SmlaNaxFrag, 32>& s,
      const thread vec<T, 4> (&q)[2],
      const thread vec<T, 4> (&k)[4]) {
    // Fragments: a is all 16 heads; b0, b1 are picks 0-15 and 16-31, as rows of k.
    frag<T> a, b0, b1;
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short j = 0; j < 4; j++) {
        a[i * 4 + j] = q[i][j];
        b0[i * 4 + j] = k[i][j];
        b1[i * 4 + j] = k[2 + i][j];
      }
    }
    mma<true>(s.f[0][0], s.f[0][1], a, b0, b1);
  }

  // o[16 x 32] += p[16 x 16] * v[16 x 32]: 32 latent columns from 16 picks, one product.
  //   o:  the output tile, 16 heads x the simdgroup's latent columns; updates its fragment
  //       columns n0, n0 + 1.
  //   p:  the probabilities of the 16 heads for the 16 picks, one fragment.
  //   v:  the 16 picks' rows of the latent cache, 32 columns as 2 fragments.
  template <typename T, short N>
  METAL_FUNC static void accumulate(
      thread frag<float> (&o)[1][N],
      short n0,
      const thread frag<float> (&p)[1],
      const thread frag<T> (&v)[2]) {
    mma<false>(o[0][n0], o[0][n0 + 1], p[0], v[0], v[1]);
  }
};
#endif

// q [rows, 16, 256]; kv, v [2 * N, 256] (the caches, N = capacity);
// idx [rows, 2304] (entries outside [0, N) are skipped); scale [1];
// out [rows, 16, 256]. Grid: 256 threads x (rows * 2) threadgroups.
template <typename F, typename T, int R, int RP, int TOPK, int WN, int G, int KVH, bool SEPV>
[[kernel]] void qwen4_sparse_attn(
  const device T* q [[buffer(0)]],
  const device T* kv [[buffer(1)]],
  const device T* v [[buffer(2)]],
  const device int32_t* idx [[buffer(3)]],
  const constant float* scale [[buffer(4)]],
  const constant uint& n_rows [[buffer(5)]],
  device T* out [[buffer(6)]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
  using ScoreTile = SmlaTile<F, 32>;
  using OutTile = SmlaTile<F, R / WN>;
  constexpr int LATW = R / WN;
  constexpr int BLK = 32 * WN;
  constexpr short FE = F::kSize * F::kSize;
  constexpr short FV = FE / 32;
  constexpr short TM = ScoreTile::kM;
  constexpr int H = 16;

  const ushort lane = thread_index_in_simdgroup;
  const short g = simdgroup_index_in_threadgroup;
  const uint N = n_rows;
  const int nhg = H / G;
  const int tgid = threadgroup_position_in_grid.y;
  const int qi = tgid / nhg;
  const int h0 = (tgid % nhg) * G;
  const short2 sc = smla_coord<F>(lane);
  const short fn = sc.x, fm = sc.y;
  // The first row of the group's kv head.
  const long kvh = long((tgid % nhg) * KVH / nhg) * N;
  const device T* vh = (SEPV ? v : kv) + kvh * R;

  metal::array<const device T*, 2> qrow;
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    const short hr = fm + 8 * i;
    const long row = (long)qi * H + h0 + (hr < G ? hr : 0);
    qrow[i] = q + row * R + F::q_offset(fn);
  }
  OutTile o;
  SMLA_UNROLL for (short i = 0; i < TM; i++) {
    SMLA_UNROLL for (short n = 0; n < OutTile::kN; n++) o.f[i][n] = 0;
  }
  float2 m = float2(-FLT_MAX);
  float2 l = 0;
  threadgroup float pbuf[BLK * 16];
  threadgroup float2 mbuf[WN * 32];
  threadgroup float2 lbuf[WN * 32];
  const device int* ip = idx + (long)qi * TOPK;
  const float sl2 = scale[0] * M_LOG2E_F;

  for (int kb = 0; kb < TOPK; kb += BLK) {
    const int k0 = kb + 32 * g;
    metal::array<const device T*, F::kKeys> kr;
    SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
      const int r = ip[k0 + F::key(n, fn, fm)];
      const long row = kvh + (uint(r) < N ? r : 0);
      kr[n] = kv + row * R + F::k_offset(fn, fm);
    }
    ScoreTile s;
    SMLA_UNROLL for (short i = 0; i < TM; i++) {
      SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[i][n] = 0;
    }
    _Pragma("clang loop unroll_count(F::kQKUnroll)") for (int c = 0; c < R; c += F::kStep) {
      smla_score_step<F, T>(s, qrow, kr, c);
    }

    bool valid[ScoreTile::kCols];
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
      valid[c] = uint(ip[k0 + ScoreTile::col(c, fn)]) < N;
    }
    float2 rmax = float2(-FLT_MAX);
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        s.at(r, c) = valid[c] ? s.at(r, c) * sl2 : -FLT_MAX;
        rmax[r] = max(rmax[r], s.at(r, c));
      }
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(1)));
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(8)));
    }
    mbuf[g * 32 + lane] = rmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 mn = m;
    SMLA_UNROLL for (short w = 0; w < WN; w++) mn = max(mn, mbuf[w * 32 + lane]);
    const float2 fac = float2(fast::exp2(m[0] - mn[0]), fast::exp2(m[1] - mn[1]));
    m = mn;
    float2 rs = 0;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        const float p = valid[c] ? fast::exp2(s.at(r, c) - mn[r]) : 0.f;
        s.at(r, c) = p;
        rs[r] += p;
      }
      rs[r] += simd_shuffle_xor(rs[r], ushort(1));
      rs[r] += simd_shuffle_xor(rs[r], ushort(8));
    }
    SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) {
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        threadgroup float* pw = pbuf + ((g * ScoreTile::kN + n) * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) pw[e] = s.f[i][n][e];
      }
    }
    lbuf[g * 32 + lane] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 rsum = 0;
    SMLA_UNROLL for (short w = 0; w < WN; w++) rsum += lbuf[w * 32 + lane];
    l = l * fac + rsum;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) o.at(r, c) *= fac[r];
    }

    _Pragma("clang loop unroll_count(F::kPVUnroll)") for (short t = 0; t < BLK / F::kSize; t++) {
      typename F::template frag<float> p[TM];
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        const threadgroup float* pr = pbuf + (t * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) p[i][e] = pr[e];
      }
      const device T* vr[F::kRows];
      SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
        const int r = ip[kb + t * F::kSize + fm + 8 * i];
        vr[i] = vh + (uint(r) < N ? long(r) : 0) * R + g * LATW;
      }
      SMLA_UNROLL for (short c0 = 0; c0 < OutTile::kCols; c0 += 8) {
        typename F::template frag<T> v[8 / F::kCols];
        SMLA_UNROLL for (short c = 0; c < 8; c++) {
          SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
            v[c / F::kCols][i * F::kCols + c % F::kCols] = vr[i][F::out_col(c0 + c, fn)];
          }
        }
        F::accumulate(o.f, c0 / F::kCols, p, v);
      }
    }
  }

  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    if (fm + 8 * r >= G) {
      continue;
    }
    const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
    device T* orow = out + ((long)qi * H + h0 + fm + 8 * r) * R + g * LATW;
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
      orow[F::out_col(c, fn)] = static_cast<T>(o.at(r, c) * inv);
    }
  }
}

template [[host_name("qwen4_sparse_attn_bf16")]] [[kernel]] decltype(qwen4_sparse_attn<SmlaFrag, bfloat16_t, 256, 0, 2304, 8, 8, 2, true>)
    qwen4_sparse_attn<SmlaFrag, bfloat16_t, 256, 0, 2304, 8, 8, 2, true>;

#if __METAL_VERSION__ >= 400
template [[host_name("qwen4_sparse_attn_nax_bf16")]] [[kernel]] decltype(qwen4_sparse_attn<SmlaNaxFrag, bfloat16_t, 256, 0, 2304, 8, 8, 2, true>)
    qwen4_sparse_attn<SmlaNaxFrag, bfloat16_t, 256, 0, 2304, 8, 8, 2, true>;
#endif
// clang-format on
