#pragma once
#include "qwen4.h"

// The two halves of one 64-column tile hold 32 gate and 32 up
// outputs. Round each projection to BF16 before the activation as usual.
struct NaxSwiGLU {
    static inline void store(const thread NAXTile<float, 1, 4>& tile,
                             device bfloat* out, int stride, int rows) {
        NAXTile<bfloat, 1, 2> act;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 8; ++j) {
                const bfloat gate = bfloat(tile.val_frags[i][j]);
                const bfloat up = bfloat(tile.val_frags[i + 2][j]);
                act.val_frags[i][j] = qwen4_silu(gate) * up;
            }
        }
        act.store_rows(out, stride, rows);
    }
};
