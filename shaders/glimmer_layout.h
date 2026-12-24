#pragma once

// Wide verification consumes 32 rows at a time. Transpose 8-value
// runs inside each 32x128 tile so all lanes read adjacent bytes. This
// permutation is applied at the existing store, never in-place.
static inline uint glimmer_wide_offset(uint row, uint col) {
    return (col >> 7) * 4096 + (col >> 3 & 3) * 1024 + (row >> 3) * 256 +
           (row & 7) * 32 + (col >> 5 & 3) * 8 + (col & 7);
}
