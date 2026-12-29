#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace nc::detail {

// A 256-thread CTA finds the one-based rank in descending bin order.
// Each lane owns a contiguous range. Only the lane containing the rank
// writes the selected bin and the number of strictly higher entries.
// The caller brackets this helper with CTA barriers for shared histograms.
template <int Bins>
__device__ __forceinline__ void decode_rank_bin(
    const uint32_t* hist, uint32_t rank, uint32_t* bin, uint32_t* above)
{
    static_assert(Bins == 2048 || Bins == 256);
    constexpr int per_lane = Bins / 256;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hi = Bins - 1 - threadIdx.x * per_lane;
    uint32_t counts[per_lane];
    uint32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        counts[i] = hist[hi - i];
        sum += counts[i];
    }
    uint32_t scan = sum;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, scan, d);
        if (lane >= d) scan += prev;
    }
    __shared__ uint32_t totals[8];
    if (lane == 31) totals[warp] = scan;
    __syncthreads();
    uint32_t before = scan - sum;
    #pragma unroll
    for (int w = 0; w < 7; ++w) {
        if (w < warp) before += totals[w];
    }
    if (before < rank && rank <= before + sum) {
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            if (before + counts[i] >= rank) {
                *bin = hi - i;
                *above = before;
                break;
            }
            before += counts[i];
        }
    }
}

} // namespace nc::detail
