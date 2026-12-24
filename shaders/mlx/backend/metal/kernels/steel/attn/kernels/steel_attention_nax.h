// Copyright © 2024-26 Apple Inc.

#include "mlx/backend/metal/kernels/steel/attn/nax.h"
#include "mlx/backend/metal/kernels/steel/attn/params.h"
#include "mlx/backend/metal/kernels/steel/attn/transforms.h"
#include "mlx/backend/metal/kernels/steel/utils.h"

using namespace mlx::steel;

///////////////////////////////////////////////////////////////////////////////
// Attention kernels
///////////////////////////////////////////////////////////////////////////////

constant bool align_Q [[function_constant(200)]];
constant bool align_K [[function_constant(201)]];

constant bool has_mask [[function_constant(300)]];
constant bool do_causal [[function_constant(301)]];
constant bool has_sinks [[function_constant(302)]];
constant bool save_lse [[function_constant(303)]];
constant int window_size [[function_constant(304)]];
constant bool has_window = window_size > 0;

template <typename T>
struct TransformScale {
  T scale;
  METAL_FUNC TransformScale(T scale_) thread : scale(scale_) {}

  METAL_FUNC T apply(T x) const thread {
    return scale * x;
  }
};

struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};

struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};

struct SubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x - y;
  }
};

struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};

struct DivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x / y;
  }
};

// clang-format off
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int BV,
    int WM,
    int WN,
    typename MaskType = float,
    typename AccumType = float,
    bool CacheQ = false,
    int QPitch = 0,
    int KVPitch = 0>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant AttnParams* params [[buffer(4)]],
    const constant AttnMaskParams* mask_params [[buffer(5), function_constant(has_mask)]],
    const device MaskType* mask [[buffer(6), function_constant(has_mask)]],
    const device T* sinks [[buffer(7), function_constant(has_sinks)]],
    device float* lse [[buffer(8), function_constant(save_lse)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) { // clang-format on

  // Pacifying compiler
  (void)lid;
  (void)simd_lane_id;

  // Move to correct block
  // Glimmer's global prefill always reads a dense interleaved layout.
  // Other attention layouts continue to provide their pitches at runtime.
  const int q_pitch = QPitch ? QPitch : int(params->Q_strides[2]);
  const int k_pitch = KVPitch ? KVPitch : int(params->K_strides[2]);
  const int v_pitch = KVPitch ? KVPitch : int(params->V_strides[2]);
  ulong3 tidl{tid.x, tid.y, tid.z};

  Q += tidl.z * params->Q_strides[0] + // Batch
      tidl.y * params->Q_strides[1] + // Head
      tidl.x * BQ * params->Q_strides[2]; // Sequence

  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
  K += tidl.z * params->K_strides[0] + // Batch
      kv_head_idx * params->K_strides[1]; // Head

  V += tidl.z * params->V_strides[0] + // Batch
      kv_head_idx * params->V_strides[1]; // Head

  O += tidl.z * params->O_strides[0] + // Batch
      tidl.y * params->O_strides[1] + // Head
      tidl.x * BQ * params->O_strides[2]; // Sequence

  if (save_lse) {
    // [B, H, qL], contiguous.
    lse += tidl.z * params->H * params->qL + // Batch
        tidl.y * params->qL + // Head
        tidl.x * BQ; // Sequence
  }

  if (has_mask) {
    mask += tidl.z * mask_params->M_strides[0] + // Batch
        tidl.y * mask_params->M_strides[1]; // Head
  }

  const metal::uniform<float> scale2 =
      make_uniform(params->scale) * make_uniform(1.44269504089f);

  // Prepare MMA tiles
  constexpr short kU = 16;

  constexpr int kNWarps = WM * WN;
  static_assert(
      BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0,
      "Each simdgroup must host atleast 1 simdgroup matrix along Q sequence.");

  // Q seq frags per warp
  constexpr int TQ = BQ / (kNWarps * kU);
  // HeadDim frags (all warps load the same frags)
  constexpr int TD = BD / kU;
  constexpr int TV = BV / kU;
  static_assert(BD % kU == 0 && BV % (2 * kU) == 0, "Invalid head dimensions");
  // KV seq frags per warp
  constexpr short TK = BK / kU;

  static_assert(TQ == 1, "Check TQ");
  using otile_t = NAXTile<AccumType, TQ, TV>;
  otile_t Otile;

  Otile.clear();

  // Prepare mma tile offsets
  const short tm = kU * TQ * simd_group_id;
  Q += tm * q_pitch;

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  // Init row reduction variables
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};

  // Init to -Inf
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  if (has_sinks) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = M_LOG2E_F * static_cast<AccumType>(sinks[tidl.y]);
      sum_score[i] = 1;
    }
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;

  // Blocks before this are ignored
  int kb_start = 0;

  // First block with no masked block edge
  int kb_win_lo = 0;
  // Last block with no masked block edge
  int kb_win_hi = params->NK;

  // Query positions covered by this block are [q_min, q_max)
  const int q_max = (tid.x + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);

  if (do_causal) {
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);

    kb_min_causal = (q_min / BK);
  } else if (has_window) {
    int k_max = q_max + window_size - 1;
    kb_lim = (k_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
  }

  if (has_window) {
    // The smallest k this block attends to is decided by the window
    int k_min = max(0, q_min - window_size + 1);
    kb_start = k_min / BK;

    // Move the K and V pointers to the first key block
    K += kb_start * BK * params->K_strides[2];
    V += kb_start * BK * params->V_strides[2];

    // All queries in the block [q_min, q_max) attend to
    // keys [common_k_min, common_k_max)
    auto common_k_min = max(0, q_max - window_size);
    auto common_k_max = q_min + window_size;
    kb_win_lo = (common_k_min + BK - 1) / BK;
    kb_win_hi = common_k_max / BK;
  }

  const bool is_last_bq = int(tid.x) == (params->NQ_aligned);
  // const bool is_last_tq = int(simd_group_id) >= (params->qL_rem / UQ);
  const bool is_last_q = is_last_bq;

  const short lim_rows_q = params->qL_rem - tm;
  const short lim_rows_k = params->kL_rem;

  // Peregrine: a Glimmer SIMD group reuses one 16x128 query for every KV tile.
  NAXTile<T, 1, 1> query[TD];
  if constexpr (CacheQ) {
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < TD; d++) {
      const device T* src = Q + d * kU;
      if (!align_Q && is_last_q) {
        query[d].load_rows(src, q_pitch, lim_rows_q);
      } else {
        query[d].load(src, q_pitch);
      }
    }
  }

  // Loop over KV seq length
  for (int kb = kb_start; kb < kb_lim; kb++) {
    const int is_last_k = (kb == (params->NK_aligned));

    // Do S = Q @ K.T
    using stile_t = NAXTile<AccumType, TQ, TK>;
    stile_t Stile;

    Stile.clear();

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        // Unrolling the head-dim loop by 4, rather than fully, potentially
        // lets the compiler interleave the next K-tile loads with the running
        // mma chain instead of hoisting all TD loads up front and is faster
        // for head dim 128.
#pragma clang loop unroll_count(CacheQ ? TD : 4)
        for (short id = 0; id < TD; id++) {
          NAXTile<T, 1, 1> Qtile;
          NAXTile<T, 2, 1> Ktile;

          const int Q_load_off = iq * kU * q_pitch + id * kU;
          const int K_load_off = ik * kU * k_pitch + id * kU;

          if constexpr (CacheQ) {
            Qtile = query[id];
          } else if (!align_Q && is_last_q) {
            Qtile.load_rows(
                Q + Q_load_off,
                q_pitch,
                lim_rows_q - iq * kU);
          } else {
            Qtile.load(Q + Q_load_off, q_pitch);
          }

          if (!align_K && is_last_k) {
            Ktile.load_rows(
                K + K_load_off,
                k_pitch,
                lim_rows_k - ik * kU);
          } else {
            Ktile.load(K + K_load_off, k_pitch);
          }

          stile_t::NAXFrag_t::mma(
              Stile.frag_at(iq, ik),
              Stile.frag_at(iq, ik + 1),
              Qtile.frag_at(0, 0),
              metal::false_type{},
              Ktile.frag_at(0, 0),
              Ktile.frag_at(1, 0),
              metal::true_type{});
        }
      }
    }

    // Scale S
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= float(scale2);
    }

    // Mask out length sequence
    if (!align_K && is_last_k) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short col_pos = ik * kU + sn;

          thread auto& fg = Stile.frag_at(iq, ik);

          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < params->kL_rem) ? fg[loc] : neg_inf;
            }
          }
        }
      }
    }

    // Mask out if causal or at the window edge
    const bool is_causal_masked = do_causal && (kb >= kb_min_causal);
    const bool is_win_lo_masked = has_window && (kb < kb_win_lo);
    const bool is_win_hi_masked = has_window && !do_causal && (kb >= kb_win_hi);

    if (is_causal_masked || is_win_lo_masked || is_win_hi_masked) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + params->qL_off + tm;
      const int base_col = kb * BK;

      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(iq, ik);

          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto r =
                  base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const auto c = base_col + ik * kU + jj + sn;
              const auto loc = ii * stile_t::kFragThrCols + jj;

              if (has_window) {
                if (is_causal_masked) {
                  fg[loc] = (r < c) ? neg_inf : fg[loc];
                }
                if (is_win_lo_masked) {
                  fg[loc] = ((r - c) >= window_size) ? neg_inf : fg[loc];
                }
                if (is_win_hi_masked) {
                  fg[loc] = ((c - r) >= window_size) ? neg_inf : fg[loc];
                }
              } else if (do_causal) {
                fg[loc] = (r < c) ? neg_inf : fg[loc];
              }
            }
          }
        }
      }
    }

    // Other masking as needed
    if (has_mask) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + tm;
      const int base_col = kb * BK;

      constexpr bool is_bool = is_same_v<MaskType, bool>;
      using melem_t = typename metal::conditional_t<is_bool, bool, AccumType>;
      using mtile_t = NAXTile<melem_t, TQ, TK>;
      using mfrag_t = typename mtile_t::frag_type;

      if (base_row + BQ <= params->qL && base_col + BK <= params->kL) {
        for (short iq = 0; iq < TQ; iq++) {
          STEEL_PRAGMA_UNROLL
          for (short ik = 0; ik < TK; ik++) {
            const int row_pos = base_row + iq * kU;
            const int col_pos = base_col + ik * kU;

            mfrag_t mfrag;
            mtile_t::NAXFrag_t::load(
                mfrag,
                mask,
                int64_t(mask_params->M_strides[2]),
                Int<1>{},
                row_pos,
                col_pos);

            thread auto& fg = Stile.frag_at(iq, ik);

            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
              if constexpr (is_bool) {
                fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
              } else {
                fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
              }
            }
          }
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short iq = 0; iq < TQ; iq++) {
          STEEL_PRAGMA_UNROLL
          for (short ik = 0; ik < TK; ik++) {
            const int row_pos = base_row + iq * kU;
            const int col_pos = base_col + ik * kU;

            mfrag_t mfrag;
            mtile_t::NAXFrag_t::load_safe(
                mfrag,
                mask,
                int64_t(mask_params->M_strides[2]),
                Int<1>{},
                params->qL,
                params->kL,
                row_pos,
                col_pos);

            thread auto& fg = Stile.frag_at(iq, ik);

            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
              if constexpr (is_bool) {
                fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
              } else {
                fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
              }
            }
          }
        }
      }
    }

    // Peregrine: for aligned, global Glimmer tiles, issue the V loads
    // before softmax. Preserve the order of the probability x V product.
    const bool early = CacheQ && align_K && do_causal && !has_window;
    NAXTile<T, 1, 2> values[TV / 2][TK];
    if (early) {
      STEEL_PRAGMA_UNROLL
      for (short d = 0; d < TV / 2; ++d) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          values[d][ik].load(
              V + ik * kU * v_pitch + d * 2 * kU,
              v_pitch);
        }
      }
    }

    // Do softmax

    // Temp variables
    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    // Row max
    Stile.template row_reduce<MaxOp>(new_max);

    // exp(Si - rowmax(Si))
    Stile.template row_bin_op<ExpSubOp>(new_max);

    // Factor exp(rowmax(Si) - rowmax(Si-1))
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    // Row Sum
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);

    // Update O
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // Do O = P @ V
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TV; id += 2) {
        if constexpr (BV == 128) {
          if (id == 4) {
            threadgroup_barrier(mem_flags::mem_none);
          }
        }

        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;

          const int V_load_off = ik * kU * v_pitch + id * kU;

          if (early) {
            Vtile = values[id / 2][ik];
          } else if (!align_K && is_last_k) {
            Vtile.load_rows(
                V + V_load_off,
                v_pitch,
                lim_rows_k - ik * kU);
          } else {
            Vtile.load(V + V_load_off, v_pitch);
          }

          otile_t::NAXFrag_t::mma(
              Otile.frag_at(iq, id),
              Otile.frag_at(iq, id + 1),
              Stile.frag_at(iq, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    }

    // Prepare for next iteration
    K += BK * k_pitch;
    V += BK * v_pitch;
  }

  // Normalize output

  threadgroup_barrier(mem_flags::mem_none);

  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }

  Otile.template row_bin_op<MulOp>(rcp);

  if (save_lse && sn == 0) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const short r = tm + i * otile_t::kFragRowsJump + sm;
      if (align_Q || !is_last_q || r < params->qL_rem) {
        lse[r] = max_score[i] * M_LN2_F + metal::log(sum_score[i]);
      }
    }
  }

  // Store results
  O += tm * int(params->O_strides[2]);

  if (!align_Q && is_last_q) {
    if (lim_rows_q <= 0)
      return;

    Otile.store_rows(O, int(params->O_strides[2]), lim_rows_q);
  } else {
    Otile.store(O, int(params->O_strides[2]));
  }
}

///////////////////////////////////////////////////////////////////////////////
// Head-dim split attention kernel
///////////////////////////////////////////////////////////////////////////////

// Split wide heads across WN simdgroups to reduce the accumulator working set.
// Each group owns one D slice. The groups exchange their partial Q@K.T scores
// through threadgroup memory and reduce them in the same order. Each group then
// runs softmax and accumulates its P@V slice.

// clang-format off
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int WM,
    int WN,
    typename MaskType = float,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention_nax_dsplit(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant AttnParams* params [[buffer(4)]],
    const constant AttnMaskParams* mask_params [[buffer(5), function_constant(has_mask)]],
    const device MaskType* mask [[buffer(6), function_constant(has_mask)]],
    const device T* sinks [[buffer(7), function_constant(has_sinks)]],
    device float* LSE [[buffer(8), function_constant(save_lse)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) { // clang-format on

  // Pacifying compiler
  (void)lid;

  // Move to correct block
  ulong3 tidl{tid.x, tid.y, tid.z};

  Q += tidl.z * params->Q_strides[0] + // Batch
      tidl.y * params->Q_strides[1] + // Head
      tidl.x * BQ * params->Q_strides[2]; // Sequence

  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
  K += tidl.z * params->K_strides[0] + // Batch
      kv_head_idx * params->K_strides[1]; // Head

  V += tidl.z * params->V_strides[0] + // Batch
      kv_head_idx * params->V_strides[1]; // Head

  O += tidl.z * params->O_strides[0] + // Batch
      tidl.y * params->O_strides[1] + // Head
      tidl.x * BQ * params->O_strides[2]; // Sequence

  if (has_mask) {
    mask += tidl.z * mask_params->M_strides[0] + // Batch
        tidl.y * mask_params->M_strides[1]; // Head
  }

  const metal::uniform<float> scale2 =
      make_uniform(params->scale) * make_uniform(1.44269504089f);

  // Prepare MMA tiles
  constexpr short kU = 16;

  // The WM simdgroups along the first warp dimension split the Q sequence;
  // the WN simdgroups along the second split the head dim.
  static_assert(
      WN == 2 || WN == 4, "The head-dim split kernel needs WN == 2 or WN == 4");
  constexpr int kNWarps = WM;
  static_assert(
      BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0,
      "Each simdgroup must host atleast 1 simdgroup matrix along Q sequence.");

  // Q seq frags per warp
  constexpr int TQ = BQ / (kNWarps * kU);
  // HeadDim frags over the full head dim
  constexpr int TD = BD / kU;
  // KV seq frags per warp
  constexpr short TK = BK / kU;

  static_assert(TQ == 1, "Check TQ");
  static_assert(TD % WN == 0, "The head dim must split evenly across WN");

  // HeadDim frags / columns owned by each of the WN simdgroups of a row group
  constexpr int TDh = TD / WN;
  constexpr int BDh = BD / WN;

  static_assert(TDh % 2 == 0, "P@V accumulates output fragments in pairs");
  static_assert(TK % 2 == 0, "S fragments are computed pair by pair");

  const short row_group = simd_group_id / WN;
  const short d_group = simd_group_id % WN;

  using otile_t = NAXTile<AccumType, TQ, TDh>;
  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * row_group;
  Q += tm * int(params->Q_strides[2]) + d_group * BDh;
  K += d_group * BDh;
  V += d_group * BDh;
  O += tm * int(params->O_strides[2]) + d_group * BDh;

  constexpr short kRowsPT = otile_t::kRowsPerThread;

  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  if (has_sinks) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = M_LOG2E_F * static_cast<AccumType>(sinks[tidl.y]);
      sum_score[i] = 1;
    }
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;

  // Blocks before this are ignored
  int kb_start = 0;

  // First block with no masked block edge
  int kb_win_lo = 0;
  // Last block with no masked block edge
  int kb_win_hi = params->NK;

  // Query positions covered by this block are [q_min, q_max)
  const int q_max = (tid.x + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);

  if (do_causal) {
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);

    kb_min_causal = (q_min / BK);
  } else if (has_window) {
    int k_max = q_max + window_size - 1;
    kb_lim = (k_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
  }

  if (has_window) {
    // The smallest k this block attends to is decided by the window
    int k_min = max(0, q_min - window_size + 1);
    kb_start = k_min / BK;

    // Move the K and V pointers to the first key block
    K += kb_start * BK * params->K_strides[2];
    V += kb_start * BK * params->V_strides[2];

    // All queries in the block [q_min, q_max) attend to
    // keys [common_k_min, common_k_max)
    auto common_k_min = max(0, q_max - window_size);
    auto common_k_max = q_min + window_size;
    kb_win_lo = (common_k_min + BK - 1) / BK;
    kb_win_hi = common_k_max / BK;
  }

  const bool is_last_q = int(tid.x) == (params->NQ_aligned);
  const short lim_rows_q = params->qL_rem - tm;
  const short lim_rows_k = params->kL_rem;

  using stile_t = NAXTile<AccumType, TQ, TK>;
  constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;

  // One slot per (row group, D group) in per-lane-linear layout. All groups
  // share the fragment-to-lane mapping.
  threadgroup AccumType s_xchg[WM][WN][TK * kEPF * 32];

  // Keep the simdgroup's Q slice resident in registers for the whole KV
  // loop: TDh fragments of T are cheap next to the accumulators.
  NAXTile<T, 1, 1> Qtiles[TDh];
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TDh; id++) {
    const int Q_load_off = id * kU;
    if (!align_Q && is_last_q) {
      Qtiles[id].load_rows(
          Q + Q_load_off, int(params->Q_strides[2]), lim_rows_q);
    } else {
      Qtiles[id].load(Q + Q_load_off, int(params->Q_strides[2]));
    }
  }

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  // Loop over KV seq length
  for (int kb = kb_start; kb < kb_lim; kb++) {
    const int is_last_k = (kb == (params->NK_aligned));

    stile_t Stile;
    Stile.clear();

    // S = Q @ K.T for this D slice.
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        NAXTile<T, 2, 1> Ktile;
        const int K_load_off = ik * kU * int(params->K_strides[2]) + id * kU;

        if (!align_K && is_last_k) {
          Ktile.load_rows(
              K + K_load_off, int(params->K_strides[2]), lim_rows_k - ik * kU);
        } else {
          Ktile.load(K + K_load_off, int(params->K_strides[2]));
        }

        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, ik),
            Stile.frag_at(0, ik + 1),
            Qtiles[id].frag_at(0, 0),
            metal::false_type{},
            Ktile.frag_at(0, 0),
            Ktile.frag_at(1, 0),
            metal::true_type{});
      }
    }

    // Exchange all partial scores and reduce them in a fixed order.
    threadgroup AccumType* slot = s_xchg[row_group][d_group];
    const short base = short(simd_lane_id) * (TK * kEPF);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; i++) {
        slot[base + ik * kEPF + i] = s[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; i++) {
        s[i] = s_xchg[row_group][0][base + ik * kEPF + i];
      }
      STEEL_PRAGMA_UNROLL
      for (short peer_group = 1; peer_group < WN; peer_group++) {
        const threadgroup AccumType* peer = s_xchg[row_group][peer_group];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          s[i] += peer[base + ik * kEPF + i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale S
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= float(scale2);
    }

    // Mask out length sequence
    if (!align_K && is_last_k) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const short col_pos = ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = ((col_pos + jj) < params->kL_rem) ? fg[loc] : neg_inf;
          }
        }
      }
    }

    // Mask out if causal or at the window edge
    const bool is_causal_masked = do_causal && (kb >= kb_min_causal);
    const bool is_win_lo_masked = has_window && (kb < kb_win_lo);
    const bool is_win_hi_masked = has_window && !do_causal && (kb >= kb_win_hi);

    if (is_causal_masked || is_win_lo_masked || is_win_hi_masked) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + params->qL_off + tm;
      const int base_col = kb * BK;

      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto r = base_row + ii * stile_t::kFragRowsJump + sm;
            const auto c = base_col + ik * kU + jj + sn;
            const auto loc = ii * stile_t::kFragThrCols + jj;

            if (has_window) {
              if (is_causal_masked) {
                fg[loc] = (r < c) ? neg_inf : fg[loc];
              }
              if (is_win_lo_masked) {
                fg[loc] = ((r - c) >= window_size) ? neg_inf : fg[loc];
              }
              if (is_win_hi_masked) {
                fg[loc] = ((c - r) >= window_size) ? neg_inf : fg[loc];
              }
            } else if (do_causal) {
              fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
          }
        }
      }
    }

    // Other masking as needed
    if (has_mask) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + tm;
      const int base_col = kb * BK;

      constexpr bool is_bool = is_same_v<MaskType, bool>;
      using melem_t = typename metal::conditional_t<is_bool, bool, AccumType>;
      using mtile_t = NAXTile<melem_t, TQ, TK>;
      using mfrag_t = typename mtile_t::frag_type;

      if (base_row + kU <= params->qL && base_col + BK <= params->kL) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const int row_pos = base_row;
          const int col_pos = base_col + ik * kU;

          mfrag_t mfrag;
          mtile_t::NAXFrag_t::load(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              row_pos,
              col_pos);

          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
            } else {
              fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
            }
          }
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const int row_pos = base_row;
          const int col_pos = base_col + ik * kU;

          mfrag_t mfrag;
          mtile_t::NAXFrag_t::load_safe(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              params->qL,
              params->kL,
              row_pos,
              col_pos);

          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
            } else {
              fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
            }
          }
        }
      }
    }

    // Do softmax in each D group; the row statistics are cheap.
    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);

    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // O = P @ V for this D slice.
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        NAXTile<T, 1, 2> Vtile;

        const int V_load_off = ik * kU * int(params->V_strides[2]) + id * kU;

        if (!align_K && is_last_k) {
          Vtile.load_rows(
              V + V_load_off, int(params->V_strides[2]), lim_rows_k - ik * kU);
        } else {
          Vtile.load(V + V_load_off, int(params->V_strides[2]));
        }

        otile_t::NAXFrag_t::mma(
            Otile.frag_at(0, id),
            Otile.frag_at(0, id + 1),
            Stile.frag_at(0, ik),
            metal::false_type{},
            Vtile.frag_at(0, 0),
            Vtile.frag_at(0, 1),
            metal::false_type{});
      }
    }

    // Next block
    K += BK * int(params->K_strides[2]);
    V += BK * int(params->V_strides[2]);
  }

  // Normalize output
  threadgroup_barrier(mem_flags::mem_none);

  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }

  if (save_lse && d_group == 0 && sn == 0) {
    const int lse_row_base = int(tid.x) * BQ + tm;
    const int lse_head_off = (int(tid.z) * params->H + int(tid.y)) * params->qL;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const int row = lse_row_base + i * stile_t::kFragRowsJump + sm;
      if (row < params->qL) {
        LSE[lse_head_off + row] = (sum_score[i] == 0)
            ? -INFINITY
            : float(M_LN2_F * (max_score[i] + metal::log2(sum_score[i])));
      }
    }
  }

  Otile.template row_bin_op<MulOp>(rcp);

  if (!align_Q && is_last_q) {
    if (lim_rows_q <= 0)
      return;
    Otile.store_rows(O, int(params->O_strides[2]), lim_rows_q);
  } else {
    Otile.store(O, int(params->O_strides[2]));
  }
}

///////////////////////////////////////////////////////////////////////////////
// Split KV attention kernel
///////////////////////////////////////////////////////////////////////////////

// clang-format off
// An alternate path shares the main prefix and substitutes a contiguous
// suffix of keys and values. Keep the same MMA and reduction indices.
template <typename T, int TM, int TN>
METAL_FUNC void glimmer_load_path(thread NAXTile<T, TM, TN>& tile, const device T *src,
                                 int stride, int last, int delta, int tail) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < TM; ++m) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < TN; ++n) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; ++r) {
        const int row = m * 16 + r * 8 + sc.y;
        const int mapped = row >= last - tail ? row + delta : row;
        const vec<T, 4> v = row <= last
            ? *(const device vec<T, 4>*)(src + mapped * stride + sc.x + n * 16)
            : vec<T, 4>(0);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
          tile.frag_at(m, n)[r * 4 + j] = v[j];
        }
      }
    }
  }
}

template <
    typename T,
    int BK,
    int BD,
    int WN,
    typename AccumType = float, bool Tree = false, bool GlobalTree = false,
    int ValuePlanes = 1, bool OneTile = false>
[[kernel, max_total_threads_per_threadgroup((Tree ? 2 : WN) * 32)]] void attention_split_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant AttnParams* params [[buffer(6)]],
    const constant int& split_blocks [[buffer(7)]],
    const device uint* depth [[buffer(8)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) { // clang-format on

  // Muse Glimmer global verification reads contiguous BF16 KV with
  // two heads. Keep all other paths generic.
  static_assert(!GlobalTree || (Tree && BK == 32 && BD == 128 && WN == 1));
  const int stride_k = GlobalTree ? 256 : int(params->K_strides[2]);
  const int stride_v = GlobalTree ? 256 : int(params->V_strides[2]);
  constexpr short kU = 16;
  constexpr int BDh = BD / WN;
  constexpr int TDh = BDh / kU;
  constexpr short TK = BK / kU;

  static_assert(WN == 1 || WN == 2, "The split kernel needs WN == 1 or 2");
  static_assert(TDh % 2 == 0, "P@V accumulates output fragments in pairs");
  static_assert(TK % 2 == 0, "S fragments are computed pair by pair");

  // Glimmer packs 16 GQA heads per verifier row and two independent
  // rows per threadgroup. A lone last row only needs the first group.
  static_assert(!Tree || WN == 1, "Each tree row must fit one SIMD group");
  const int qL = Tree ? 1 : params->qL;
  const int gqa = Tree ? 16 : params->gqa_factor;
  const int n_rows = gqa * qL;
  const int row_groups = (n_rows + kU - 1) / kU;

  // Two adjacent queries visit almost the same keys and values. Run
  // the same split of the pair side by side, keeping the original split
  // and reduction order within each row. Leave an odd final row alone.
  int x = tid.x;
  int batch = Tree ? int(tid.z * 2 + simd_group_id) : int(tid.z);
  if (Tree && batch >= params->B) return;
  if (!Tree && (tid.z | 1u) < tpg.z) {
    const uint index = tid.x + (tid.z & 1u) * tpg.x;
    batch = int((tid.z & ~1u) | (index & 1u));
    x = int(index >> 1);
  }
  const int split = x / row_groups;
  const int blocks = tpg.x / row_groups;
  const int tm = kU * (x % row_groups);
  // A narrow verification pass may not have enough independent splits
  // to occupy the device. Divide only the value dimension. Each plane
  // computes the original QK dot products in full, using the same keys,
  // the same step boundaries and the same softmax recurrence.
  static_assert(ValuePlanes == 1 ||
                ((ValuePlanes == 2 || ValuePlanes == 4) && WN == 1 && BD == 128));
  constexpr int TV = TDh / ValuePlanes;
  static_assert(TV % 2 == 0);
  const int kv_head = tid.y / ValuePlanes;
  const int plane = tid.y % ValuePlanes;
  V += plane * (BDh / ValuePlanes);
  O += plane * (BDh / ValuePlanes);
  // With Q length one, the batch number is the physical proposal
  // index. A zero batch stride shares the unrotated prefix. Otherwise
  // the rolling local window starts one key later for each depth.
  const int node = Tree ? int(depth[batch]) : batch;
  const int kv_row = Tree ? (node & 255) : batch;
  const int tail = Tree ? (node >> 8) : 0;
  const int delta = batch - kv_row;
  const int last = params->qL_off + (Tree && (GlobalTree || params->K_strides[0] == 0) ? kv_row : 0);
  const short d_group = Tree ? 0 : simd_group_id;

  using otile_t = NAXTile<AccumType, 1, TV>;
  using stile_t = NAXTile<AccumType, 1, TK>;
  constexpr short kRowsPT = otile_t::kRowsPerThread;
  constexpr short kElemsPT = stile_t::kElemsPerTile;

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  NAXTile<T, 1, 1> Qtiles[TDh];
  int q_pos[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    const int row = tm + i * otile_t::kFragRowsJump + sm;
    const int r = row % qL;
    q_pos[i] = last + r;
    if (row < n_rows) {
      const device T* q = Q + batch * (GlobalTree ? 4096 : params->Q_strides[0]) +
          (kv_head * gqa + row / qL) * (GlobalTree ? 128 : params->Q_strides[1]) +
          r * params->Q_strides[2] + d_group * BDh + sn;
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < otile_t::kFragThrCols; j++) {
          Qtiles[id].elems()[i * otile_t::kFragThrCols + j] = q[id * kU + j];
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < otile_t::kFragThrCols; j++) {
          Qtiles[id].elems()[i * otile_t::kFragThrCols + j] = T(0);
        }
      }
    }
  }

  // Up to 640 sliding or 1,280 global keys, a verifier split has
  // just one 32-key tile. The dispatch still has every original split.
  const int kb_start = OneTile ? split : split * split_blocks;
  const int kb_end = OneTile ? split + 1 : min(kb_start + split_blocks, params->NK);

  K += kv_row * (GlobalTree ? 0 : params->K_strides[0]) +
      kv_head * (GlobalTree ? 128 : params->K_strides[1]) +
      int64_t(kb_start) * BK * stride_k + d_group * BDh;
  V += kv_row * (GlobalTree ? 0 : params->V_strides[0]) +
      kv_head * (GlobalTree ? 128 : params->V_strides[1]) +
      int64_t(kb_start) * BK * stride_v + d_group * BDh;

  const metal::uniform<float> scale2 =
      make_uniform(params->scale) * make_uniform(1.44269504089f);

  otile_t Otile;
  Otile.clear();

  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  const short lim_rows_k = params->kL_rem;

  threadgroup AccumType s_xchg[kElemsPT * 32];

  // Before the fork, every proposal reads the same complete blocks.
  // Split the loop without splitting softmax. K and V and all running
  // accumulators advance from the first range into the masked suffix.
  const int border = GlobalTree
      ? clamp(min(params->qL_off + 1, last - tail) / BK, kb_start, kb_end)
      : kb_start;
  STEEL_PRAGMA_UNROLL
  for (short phase = 0; phase < (GlobalTree ? 2 : 1); ++phase) {
    const bool check = !GlobalTree || phase != 0;
    const int begin = check ? border : kb_start;
    const int end = check ? kb_end : border;
    for (int kb = begin; kb < end; ++kb) {
      const bool is_last_k = (kb == params->NK_aligned);

      stile_t Stile;
      Stile.clear();

      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TDh; id++) {
          NAXTile<T, 2, 1> Ktile;
          const int K_load_off = ik * kU * stride_k + id * kU;

          if (check && Tree && delta && kb >= (last - tail) / BK) {
            glimmer_load_path<T,2,1>(Ktile, K + K_load_off,
                stride_k, last - kb * BK - ik * kU, delta, tail);
          } else if (check && !align_K && is_last_k) {
            Ktile.load_rows(
                K + K_load_off, stride_k, lim_rows_k - ik * kU);
          } else {
            Ktile.load(K + K_load_off, stride_k);
          }

          stile_t::NAXFrag_t::mma(
              Stile.frag_at(0, ik),
              Stile.frag_at(0, ik + 1),
              Qtiles[id].frag_at(0, 0),
              metal::false_type{},
              Ktile.frag_at(0, 0),
              Ktile.frag_at(1, 0),
              metal::true_type{});
        }
      }

      if constexpr (WN > 1) {
        if (d_group == 1) {
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < kElemsPT; ii++) {
            s_xchg[ii * 32 + simd_lane_id] = Stile.elems()[ii];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d_group == 0) {
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < kElemsPT; ii++) {
            Stile.elems()[ii] += s_xchg[ii * 32 + simd_lane_id];
            s_xchg[ii * 32 + simd_lane_id] = Stile.elems()[ii];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d_group == 1) {
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < kElemsPT; ii++) {
            Stile.elems()[ii] = s_xchg[ii * 32 + simd_lane_id];
          }
        }
      }

      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < kElemsPT; ii++) {
        Stile.elems()[ii] *= float(scale2);
      }

      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      if (check && !align_K && is_last_k) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short col_pos = ik * kU + sn;
          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < lim_rows_k) ? fg[loc] : neg_inf;
            }
          }
        }
      }

      if (check && do_causal && (kb + 1) * BK > params->qL_off + 1) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const int col_pos = kb * BK + ik * kU + sn;
          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = (col_pos + jj > q_pos[ii]) ? neg_inf : fg[loc];
            }
          }
        }
      }

      // Issue value loads while the independent softmax is still ahead.
      NAXTile<T, 1, 2> values[TV / 2][TK];
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TV; id += 2) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& Vtile = values[id / 2][ik];
          const int V_load_off = ik * kU * stride_v + id * kU;

          if (check && Tree && delta && kb >= (last - tail) / BK) {
            glimmer_load_path<T,1,2>(Vtile, V + V_load_off,
                stride_v, last - kb * BK - ik * kU, delta, tail);
          } else if (check && !align_K && is_last_k) {
            Vtile.load_rows(
                V + V_load_off, stride_v, lim_rows_k - ik * kU);
          } else {
            Vtile.load(V + V_load_off, stride_v);
          }
        }
      }

      metal::vec<AccumType, kRowsPT> new_max;
      metal::vec<AccumType, kRowsPT> factor;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        new_max[i] = max_score[i];
      }

      Stile.template row_reduce<MaxOp>(new_max);
      Stile.template row_bin_op<ExpSubOp>(new_max);

      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        if constexpr (!OneTile) factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
      }

      // Rescaling the previous numerator and denominator only matters
      // across tiles. Both start at zero in the one-tile specialization.
      if constexpr (!OneTile) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; ++i) {
          sum_score[i] = sum_score[i] * factor[i];
        }
      }

      Stile.template row_reduce<SumOp>(sum_score);

      if constexpr (!OneTile) Otile.template row_bin_op<MulOp>(factor);

      simdgroup_barrier(mem_flags::mem_none);

      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TV; id += 2) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& Vtile = values[id / 2][ik];
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(0, id),
              Otile.frag_at(0, id + 1),
              Stile.frag_at(0, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }

      K += BK * stride_k;
      V += BK * stride_v;
    }
  }

  metal::vec<AccumType, kRowsPT> keep;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    keep[i] = (max_score[i] == Limits<AccumType>::finite_min) ? 0 : 1;
    sum_score[i] *= keep[i];
  }
  Otile.template row_bin_op<MulOp>(keep);

  const int64_t row0 = (int64_t(batch) * (GlobalTree ? 32 : params->H) + kv_head * gqa) * qL;
  if (d_group == 0 && sn == 0 && plane == 0) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const int row = tm + i * otile_t::kFragRowsJump + sm;
      if (row < n_rows) {
        const int64_t idx = (row0 + row) * blocks + split;
        sums[idx] = sum_score[i];
        maxs[idx] = max_score[i] * M_LN2_F;
      }
    }
  }

  O += (row0 + tm) * blocks * BD + split * BD + d_group * BDh;
  Otile.store_rows(O, blocks * BD, n_rows - tm);
}
