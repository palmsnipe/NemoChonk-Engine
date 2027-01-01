// Standalone CPU unit tests for PinnedUploadRing segment bookkeeping.
#include "nc_upload_cursor.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

void test_wrap_waits_before_reuse() {
    nc::UploadCursor<4, 256, 64> cur;
    bool fenced[4] = {};
    int waits = 0;
    std::vector<uint8_t> staging(4 * 256, 0);

    // 5 full segments on stream 1: segments 0..3 fill without waiting, then wrapping to seg 0 must wait.
    for (int i = 0; i < 5; ++i) {
        size_t total = 0;
        cur.put(
            1, 256,
            [&](int seg) { fenced[seg] = true; },
            [&](int seg) {
                assert(fenced[seg]);
                fenced[seg] = false;
                ++waits;
            },
            [&](size_t at, size_t from, size_t n) {
                assert(at + n <= staging.size());
                assert(at % 64 == 0);
                total += n;
                (void)from;
            });
        assert(total == 256);
    }
    assert(waits == 1);
}

void test_stream_switch_fences_segment() {
    nc::UploadCursor<4, 256, 64> cur;
    int fence_count = 0;
    int last_fenced = -1;

    cur.put(1, 32, [&](int s) { ++fence_count; last_fenced = s; }, [](int) {}, [](size_t, size_t, size_t) {});
    assert(fence_count == 0);
    const int seg_before = cur.segment();

    // Switching streams must fence the previous segment so one event never spans two streams.
    cur.put(2, 32, [&](int s) { ++fence_count; last_fenced = s; }, [](int) {}, [](size_t, size_t, size_t) {});
    assert(fence_count == 1);
    assert(last_fenced == seg_before);
    assert(cur.segment() != seg_before);
}

void test_oversized_copy_splits_cleanly() {
    nc::UploadCursor<4, 256, 64> cur;
    std::vector<uint8_t> src(700);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i & 0xff);
    std::vector<uint8_t> dst(700, 0);

    cur.put(
        1, src.size(),
        [](int) {},
        [](int) {},
        [&](size_t at, size_t from, size_t n) {
            assert(at + n <= 4 * 256);
            for (size_t j = 0; j < n; ++j) dst[from + j] = src[from + j];
        });
    assert(dst == src);
}

} // namespace

int main() {
    test_wrap_waits_before_reuse();
    test_stream_switch_fences_segment();
    test_oversized_copy_splits_cleanly();
    return 0;
}
