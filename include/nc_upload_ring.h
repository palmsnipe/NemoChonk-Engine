#pragma once
// Stream-ordered host-to-device staging ring.
// Copies bytes into pinned host staging before returning and enqueues cudaMemcpyAsync in
// stream order, so callers may immediately mutate or free temporary host buffers without
// racing queued GPU work or blocking on cudaStreamSynchronize.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

#include "nc_types.h"
#include "nc_upload_cursor.h"

namespace nc {

// One ring per rank, used only by the thread that issues GPU work (never during graph capture).
class PinnedUploadRing {
public:
    static constexpr int    SEGS = 8;
    static constexpr size_t SEG_BYTES = size_t(1) << 20;

    PinnedUploadRing() = default;
    ~PinnedUploadRing() {
        if (!base_) return;
        for (cudaEvent_t e : ev_) cudaEventDestroy(e);
        cudaFreeHost(base_);
    }

    PinnedUploadRing(const PinnedUploadRing&) = delete;
    PinnedUploadRing& operator=(const PinnedUploadRing&) = delete;

    void upload(void* d_dst, const void* h_src, size_t bytes, cudaStream_t stream) {
        if (bytes == 0) return;
        if (!base_) {
            NC_CUDA_CHECK(cudaHostAlloc(&base_, SEGS * SEG_BYTES, cudaHostAllocDefault));
            for (cudaEvent_t& e : ev_) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            }
        }
        cur_.put(
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)), bytes,
            [&](int seg) { NC_CUDA_CHECK(cudaEventRecord(ev_[seg], prev_stream_)); },
            [&](int seg) {
                if (cudaEventQuery(ev_[seg]) == cudaSuccess) return;
                NC_CUDA_CHECK(cudaEventSynchronize(ev_[seg]));
            },
            [&](size_t at, size_t from, size_t n) {
                uint8_t* staged = static_cast<uint8_t*>(base_) + at;
                std::memcpy(staged, static_cast<const uint8_t*>(h_src) + from, n);
                NC_CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<uint8_t*>(d_dst) + from, staged, n,
                    cudaMemcpyHostToDevice, stream));
                prev_stream_ = stream;
            });
    }

private:
    void* base_ = nullptr;
    cudaEvent_t ev_[SEGS] = {};
    UploadCursor<SEGS, SEG_BYTES> cur_;
    cudaStream_t prev_stream_ = nullptr;
};

} // namespace nc
