// Standalone CPU coverage for prefill chunk splits and prefix-checkpoint placement.
#undef NDEBUG
#include "nc_prefill_chunk.h"
#include <cassert>
#include <random>
#include <vector>

using Tokens = std::vector<int>;

static const int INST = nc::TEKKEN_INST_TOKEN_ID;
static const int INST_END = 4;

static void append(Tokens& out, int count, int tok) { out.insert(out.end(), count, tok); }

struct Prefill {
    Tokens chunks;       // Length of each forward pass
    Tokens checkpoints;  // Published prefix lengths, including the end of the prompt
};

// Same loop as the scheduler's single-slot prefill path. The scheduler picks the chunk size again for every
// chunk, depending on whether other requests are decoding, so this cycles through `sizes`.
static Prefill prefill_switching(const Tokens& prompt, const Tokens& sizes, int cached) {
    Prefill out;
    const int n = static_cast<int>(prompt.size());
    const int turn_pos = nc::turn_checkpoint_pos(prompt, cached);
    int pos = cached;
    while (pos < n) {
        const int chunk_sz = sizes[out.chunks.size() % sizes.size()];
        const int len = nc::next_prefill_chunk_len(pos, n, chunk_sz, turn_pos);
        assert(len >= 1 && len <= chunk_sz && pos + len <= n);
        pos += len;
        out.chunks.push_back(len);
        if (nc::is_intermediate_checkpoint(pos, n, chunk_sz, turn_pos)) out.checkpoints.push_back(pos);
    }
    out.checkpoints.push_back(n);
    return out;
}

static Prefill prefill(const Tokens& prompt, int chunk_sz, int cached = 0) {
    return prefill_switching(prompt, Tokens{chunk_sz}, cached);
}

// System prompt of `sys` tokens, then one user turn: a document and a question.
static Tokens chat(int sys, int doc, int question, int question_tok) {
    Tokens p;
    append(p, sys, 100);
    append(p, 1, INST);
    append(p, doc, 70);
    append(p, question, question_tok);
    append(p, 1, INST_END);
    return p;
}

static void test_turn_position() {
    assert(nc::turn_checkpoint_pos({}, 0) == -1);
    assert(nc::turn_checkpoint_pos({INST}, 0) == -1);
    assert(nc::turn_checkpoint_pos(Tokens(1000, 9), 0) == -1);

    // The boundary must add at least one page over what is already cached.
    assert(nc::turn_checkpoint_pos(chat(254, 0, 10, 80), 0) == -1);
    assert(nc::turn_checkpoint_pos(chat(255, 0, 10, 80), 0) == 256);
    assert(nc::turn_checkpoint_pos(chat(1255, 0, 10, 80), 1000) == 1256);
    assert(nc::turn_checkpoint_pos(chat(1254, 0, 10, 80), 1000) == -1);

    // An [INST] that ends the prompt is covered by the end-of-prompt checkpoint.
    Tokens p(1000, 9);
    p[999] = INST;
    assert(nc::turn_checkpoint_pos(p, 0) == -1);
    // The last boundary wins.
    p[998] = INST;
    p[500] = INST;
    assert(nc::turn_checkpoint_pos(p, 0) == 999);
}

// A shared 16K system prompt whose [INST] sits just before a 4096-token chunk end.
static void test_shared_system_prompt() {
    const Prefill r = prefill(chat(16382, 0, 1, 50), 4096);
    assert((r.checkpoints == Tokens{16383, 16385}));
    assert((r.chunks == Tokens{4096, 4096, 4096, 4095, 2}));

    // The follow-up request resumes there and adds only its own final checkpoint.
    const Prefill next = prefill(chat(16382, 0, 2048, 60), 4096, 16383);
    assert((next.chunks == Tokens{2049}));
    assert((next.checkpoints == Tokens{18432}));
}

// The split must not cost a long document in the user turn its page-aligned checkpoint. This needs more than
// one chunk after [INST]: a shorter document only has the turn boundary to resume from.
static void test_shared_document_in_user_turn() {
    assert((prefill(chat(100, 10000, 30, 80), 4096).checkpoints == Tokens{8192, 10132}));
    assert((prefill(chat(300, 10000, 30, 80), 4096).checkpoints == Tokens{301, 8448, 10332}));
    assert((prefill(chat(2000, 10000, 30, 80), 4096).checkpoints == Tokens{2001, 9984, 12032}));
    assert((prefill(chat(4999, 3999, 1, 80), 4096).checkpoints == Tokens{5000, 9001}));
}

// Page alignment must not shorten every chunk when the chunk size is not a multiple of the page size.
static void test_pass_count() {
    const Tokens p(60000, 9);
    assert(prefill(p, 4096).chunks.size() == 15);
    assert(prefill(p, 1024).chunks.size() == 59);
    assert(prefill(p, 1000).chunks.size() == 61);
}

// Other requests can start or stop decoding in the middle of a prefill.
static void test_chunk_size_switch() {
    const Tokens p(8000, 9);
    assert((prefill_switching(p, Tokens{4096, 1024, 1024, 1024}, 0).checkpoints == Tokens{4096, 7168, 8000}));
    assert((prefill_switching(p, Tokens{1024, 4096}, 0).checkpoints == Tokens{5120, 8000}));
}

// A cold multi-turn chat must not flood the prefix LRU with one checkpoint per chunk.
static void test_long_multi_turn_chat() {
    Tokens p;
    append(p, 1000, 100);
    for (int turn = 0; turn < 128; ++turn) {
        append(p, 1, INST);
        append(p, 200, 70);
        append(p, 1, INST_END);
        append(p, 299, 90);
    }
    append(p, 1, INST);
    append(p, 50, 55);
    append(p, 1, INST_END);
    assert((prefill(p, 4096).checkpoints == Tokens{61440, 65129, 65180}));
    assert((prefill(p, 1024).checkpoints == Tokens{64512, 65129, 65180}));
}

// Resuming just before [INST] must not spend a forward pass on a couple of tokens.
static void test_follow_up_turn() {
    Tokens p;
    append(p, 1405, 90);
    append(p, 1, INST);
    append(p, 400, 71);
    append(p, 1, INST_END);
    const Prefill r = prefill(p, 4096, 1404);
    assert((r.chunks == Tokens{403}));
    assert((r.checkpoints == Tokens{1807}));
}

// A fully cached prompt has nothing to prefill.
static void test_exact_hit() {
    const Tokens p = chat(2000, 0, 10, 80);
    const int n = static_cast<int>(p.size());
    assert(nc::next_prefill_chunk_len(n, n, 4096, nc::turn_checkpoint_pos(p, n)) == 0);
}

// A prompt of the greatest length the server accepts (window - 1) must not ask for more than the window: no
// number of pages covers that, so the prefill would be retried for ever.
static void test_kv_tokens_stay_within_the_window() {
    const int window = 8192;
    assert(nc::prefill_kv_tokens(0, 1000, window) == 1002);
    for (int chunk_sz : {256, 1000, 1024, 4096}) {
        const Tokens p(window - 1, 9);
        const int n = static_cast<int>(p.size());
        for (int pos = 0; pos < n;) {
            const int len = nc::next_prefill_chunk_len(pos, n, chunk_sz, -1);
            const int need = nc::prefill_kv_tokens(pos, len, window);
            assert(need >= pos + len && need <= window);
            pos += len;
        }
    }
    // Fallback sub-chunks near the window boundary must also clamp to `window`.
    for (int fb : {2048, 1024, 512, 256}) {
        const int pos = window - 1 - fb;
        const int need = nc::prefill_kv_tokens(pos, fb, window);
        assert(need == window);
    }
}

// Checks that hold for any prompt. `max_checkpoints` includes the one at the end of the prompt.
static void check_prefill(const Prefill& r, int n, int cached, int turn_pos, int max_checkpoints) {
    int covered = cached;
    for (int len : r.chunks) covered += len;
    assert(covered == n);
    assert(static_cast<int>(r.checkpoints.size()) <= max_checkpoints);
    bool published_turn = false;
    int prev = cached;
    for (int c : r.checkpoints) {
        assert(c > prev || (c == n && cached == n));
        prev = c;
        if (c == turn_pos) published_turn = true;
        else assert(c == n || c % nc::PREFILL_PAGE_TOKENS == 0);
    }
    assert(published_turn == (turn_pos >= 0));
}

static void test_random_prompts() {
    std::mt19937 rng(1);
    const Tokens chunk_sizes = {64, 256, 512, 1000, 1024, 2048, 4096};
    for (int i = 0; i < 5000; ++i) {
        const int n = 1 + static_cast<int>(rng() % 12000);
        Tokens p(n, 9);
        const int turns = static_cast<int>(rng() % 20);
        for (int t = 0; t < turns; ++t) p[rng() % n] = INST;
        const int cached = (rng() % 2) ? static_cast<int>(rng() % (n + 1)) : 0;
        const int turn_pos = nc::turn_checkpoint_pos(p, cached);
        const int chunk_sz = chunk_sizes[i % 7];

        // At most one page-aligned, one turn-boundary and one end-of-prompt checkpoint.
        const Prefill r = prefill(p, chunk_sz, cached);
        check_prefill(r, n, cached, turn_pos, 3);
        // The split and the alignment cost at most one extra pass each.
        assert(static_cast<int>(r.chunks.size()) <= (n - cached + chunk_sz - 1) / chunk_sz + 2);

        // Each of the two chunk sizes can add its own page-aligned checkpoint.
        Tokens sizes;
        for (int k = 0; k < 16; ++k) sizes.push_back((rng() % 2) ? 1024 : 4096);
        check_prefill(prefill_switching(p, sizes, cached), n, cached, turn_pos, 4);
    }
}

static void test_prefill_tail_split() {
    using nc::prefill_tail_split;
    constexpr int batch = 12288;
    // Final rounds of similar independent prompts can each have a different
    // remainder, including an exactly aligned end and a peer already split.
    for (int pos : {batch, 5 * batch, 10 * batch, 85 * batch}) {
        for (int rows = 1536; rows <= batch && pos + rows <= (1 << 20); ++rows) {
            const int end = pos + rows;
            int n = prefill_tail_split(pos, rows, end, end, pos, batch);
            assert(n > 0 && n < rows && n % 256 == 0 && rows - n <= 256);
            assert(prefill_tail_split(pos, rows, end, end, pos + n, batch) == n);
            assert(prefill_tail_split(pos + n, rows - n, end, end, pos, batch) == rows - n);
            assert(prefill_tail_split(pos, rows, end + 2, end, pos, batch) == rows);
            assert(prefill_tail_split(pos, rows, end, end, end, batch) == rows);
            assert(prefill_tail_split(pos, rows, end, end + 513, pos, batch) == rows);
            assert(prefill_tail_split(pos, rows, end, end, pos - batch, batch) == rows);
        }
    }
    assert(prefill_tail_split(0, 4096, 4096, 4096, 0, batch) == 4096);
    assert(prefill_tail_split(8193, 3000, 11193, 11193, 8193, batch) == 3000);
}

static void test_prefix_eviction_and_admission_helpers() {
    // Cost-weighted eviction ignores protected and zero-reclaim entries under page pressure.
    std::vector<nc::PrefixEvictCandidate> cands = {
        {1000, 1, 10, false},  // lowest value/page, unprotected -> victim
        {1000, 1, 10, true},   // protected -> never evicted
        {500,  1,  0, false},  // zero reclaimable pages -> skipped under page pressure
        {4000, 10, 4, false},  // newer and longer -> kept
    };
    assert(nc::total_reclaimable_unprotected_pages(cands) == 14);
    assert(nc::choose_prefix_eviction_victim(cands, true) == 0);
    // Metadata-slot replacement considers zero-reclaim unprotected entries too.
    cands[0].is_protected = true;
    assert(nc::choose_prefix_eviction_victim(cands, false) == 2);
    // All protected -> -1.
    for (auto& c : cands) c.is_protected = true;
    assert(nc::choose_prefix_eviction_victim(cands, true) == -1);
    assert(nc::choose_prefix_eviction_victim(cands, false) == -1);

    assert(nc::choose_prefix_lru_metadata_victim(cands) == -1);
    // A long previous workload should not crowd out the latest four direct
    // answers (stable + exact snapshots). Keep the oldest pinned entry.
    std::vector<nc::PrefixEvictCandidate> bank(16);
    for (int i = 0; i < 16; ++i) bank[i] = {16541, static_cast<uint64_t>(i+1), 0, i == 0};
    for (int i = 1; i <= 8; ++i) {
        int victim = nc::choose_prefix_lru_metadata_victim(bank);
        assert(victim == i);
        bank[victim] = {4201, static_cast<uint64_t>(16+i), 0, false};
    }
    assert(nc::choose_prefix_eviction_victim(bank, true) == -1);
    assert(nc::choose_prefix_lru_metadata_victim(bank) == 9);

    // Head-of-line admission thrash guard.
    assert(nc::decide_pending_admission(false, 2, 999, 999, 100, 0, 0) ==
           nc::PendingAdmissionDecision::kAdmit);
    assert(nc::decide_pending_admission(true, 1, 101, 16, 100, 50, 50) ==
           nc::PendingAdmissionDecision::kRejectOversized);
    assert(nc::decide_pending_admission(true, 1, 20, 16, 100, 16, 0) ==
           nc::PendingAdmissionDecision::kAdmit);
    assert(nc::decide_pending_admission(true, 1, 20, 16, 100, 4, 8) ==
           nc::PendingAdmissionDecision::kWaitForCapacity);
    assert(nc::decide_pending_admission(true, 1, 20, 16, 100, 4, 16) ==
           nc::PendingAdmissionDecision::kEvictThenAdmit);
    assert(nc::decide_pending_admission(true, 0, 80, 16, 100, 4, 8) ==
           nc::PendingAdmissionDecision::kAdmit);

    // Collective reclaimable page count accounts for shared pages across idle unprotected checkpoints.
    {
        // Pages 0..3 shared by 2 idle unprotected checkpoints (refcount=2); page 4 unique to entry 0;
        // page 5 unique to entry 1; page 6 shared with an active/protected slot (refcount=2, only 1 unprotected).
        std::vector<uint32_t> rc = {2, 2, 2, 2, 1, 1, 2};
        std::vector<std::vector<uint32_t>> ep = {
            {0, 1, 2, 3, 4},
            {0, 1, 2, 3, 5, 6},
            {6}, // protected
        };
        std::vector<bool> prot = {false, false, true};
        int col = nc::count_collective_reclaimable_pages(
            rc, ep.size(), prot,
            [&](size_t i) -> const std::vector<uint32_t>& { return ep[i]; });
        // Pages 0..5 are collectively reclaimable (6 pages); page 6 stays held by protected entry 2.
        assert(col == 6);
    }

    // Partial page-allocation rollback only releases appended tail.
    std::vector<uint32_t> pages = {10, 11, 12, 13};
    std::vector<uint32_t> freed;
    nc::rollback_page_tail(pages, 2, [&](uint32_t p) { freed.push_back(p); });
    assert(pages.size() == 2 && pages[0] == 10 && pages[1] == 11);
    assert(freed.size() == 2 && freed[0] == 13 && freed[1] == 12);
}

int main() {
    test_prefill_tail_split();
    constexpr size_t page = 256 * (528 + 132);
    constexpr size_t bytes = 64u << 20;
    assert(nc::mirror_fits(0, 8192, bytes, page));
    assert(nc::mirror_fits(8192, 8192, bytes, page));
    assert(nc::mirror_fits(8192, 8191, 64*page, page));
    assert(!nc::mirror_fits(8192, 8193, 64*page, page));
    assert(!nc::mirror_fits(8191, 8192, bytes, page));
    assert(!nc::mirror_fits(0, 511, bytes, page));
    assert(!nc::mirror_fits(8192, 512, bytes, page));
    assert(!nc::mirror_fits(1 << 20, 8192, bytes, page));
    // Sweep the entire 1M window with both sharded 4M profiles. Full
    // prefixes cross the mirror boundary and must return to owner-only KV.
    for (int batch : {8192, 12288}) {
        const size_t cap = size_t(batch) * 4096 * 2;
        const size_t last = cap / page * 256;
        assert(nc::mirror_fits(int(last) - batch, batch, cap, page));
        assert(!nc::mirror_fits(int(last) - batch + 256, batch, cap, page));
        for (int pos = 0; pos < (1 << 20); pos += 256) {
            const int rows = std::min(batch, (1 << 20) - pos);
            const bool fits = nc::mirror_fits(pos, rows, cap, page);
            if (fits) {
                assert(rows >= 512 && pos <= rows * 12);
                assert((size_t(pos) + rows) * 660 <= cap);
            }
        }
    }
    test_turn_position();
    test_shared_system_prompt();
    test_shared_document_in_user_turn();
    test_pass_count();
    test_chunk_size_switch();
    test_long_multi_turn_chat();
    test_follow_up_turn();
    test_exact_hit();
    test_kv_tokens_stay_within_the_window();
    test_random_prompts();
    test_prefix_eviction_and_admission_helpers();
}
