#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// Prefill chunking and prefix-checkpoint placement for paged KV mode. Free of CUDA so it can be tested on the host.
namespace nc {

constexpr int TEKKEN_INST_TOKEN_ID  = 3;   // Tekken v15 [INST]
constexpr int PREFILL_PAGE_TOKENS   = 256; // Must equal KV_PAGE_TOKENS (checked in engine.cu)

// Bound each temporary mirror by the existing peer-output buffer and by
// traffic. Copy only whole committed pages, never padding or another slot.
// Above 12 prior tokens per new row, history alone costs ~8 KiB/row.
inline bool mirror_fits(int pos, int rows, size_t capacity_bytes, size_t bytes_per_page) {
    if (pos < 0 || pos % PREFILL_PAGE_TOKENS || rows < 512 || bytes_per_page == 0)
        return false;
    const size_t end = size_t(pos) + rows;
    return size_t(pos) <= 12ull * rows &&
           (end + PREFILL_PAGE_TOKENS - 1) / PREFILL_PAGE_TOKENS <= capacity_bytes / bytes_per_page;
}

// A shared last round of full batches can serialize seconds of prompt work
// between streams. Leave one partial page for the next round. Never shorten
// a lone request or change an existing checkpoint or mixed-decode budget.
inline int prefill_tail_split(int pos, int rows, int end, int peer_end,
                              int peer_pos, int batch) {
    constexpr int page = PREFILL_PAGE_TOKENS;
    if (pos < 0 || pos % page || rows < 6 * page || pos + rows != end ||
        end < 8192 || peer_end < end - 2 * page || peer_end > end + 2 * page ||
        peer_end <= peer_pos || peer_end - peer_pos > batch)
        return rows;
    return ((end - 1) / page) * page - pos;
}

// Prompt position right after the last [INST], where prefill splits to publish an exact turn-boundary
// checkpoint. Returns -1 if there is none, or if it adds less than one KV page over the cached prefix.
inline int turn_checkpoint_pos(const std::vector<int>& prompt_ids, int cached_len) {
    for (int k = static_cast<int>(prompt_ids.size()) - 2; k + 1 - cached_len >= PREFILL_PAGE_TOKENS; --k) {
        if (prompt_ids[k] == TEKKEN_INST_TOKEN_ID) return k + 1;
    }
    return -1;
}

// Length of the next prefill chunk: stops at turn_pos if the chunk would cross it. Otherwise the chunk before
// the final one ends on a KV page boundary, so that it can publish a checkpoint even after an unaligned start.
// If the rest of the prompt fits in one chunk (e.g. a short user turn after turn_pos), there is no such chunk.
inline int next_prefill_chunk_len(int pos, int prompt_len, int chunk_sz, int turn_pos) {
    int cur_len = std::min(chunk_sz, prompt_len - pos);
    if (pos < turn_pos && turn_pos <= pos + cur_len) return turn_pos - pos;
    const int end = pos + cur_len;
    if (end < prompt_len && end + chunk_sz >= prompt_len && cur_len > PREFILL_PAGE_TOKENS) {
        cur_len -= end % PREFILL_PAGE_TOKENS;
    }
    return cur_len;
}

// Whether a chunk that ended at pos publishes an intermediate checkpoint: at the turn boundary, or at the
// last page-aligned chunk end before the final chunk. The end of the prompt is always published separately.
inline bool is_intermediate_checkpoint(int pos, int prompt_len, int chunk_sz, int turn_pos) {
    if (pos >= prompt_len) return false;
    return pos == turn_pos || (pos + chunk_sz >= prompt_len && pos % PREFILL_PAGE_TOKENS == 0);
}

// KV tokens to reserve before a prefill chunk that starts at pos: the chunk and two more, but never more than the
// slot's window. A request past it cannot get pages however many are free.
inline int prefill_kv_tokens(int pos, int cur_len, int max_seq_len) {
    return std::min(pos + cur_len + 2, max_seq_len);
}

// Cost-weighted prefix retention. Value decays with age relative to the newest LRU timestamp; page
// eviction ranks by value per reclaimable physical page so a victim must free at least one page
// (zero-reclaim metadata-only entries are excluded from page-pressure eviction).
struct PrefixEvictCandidate {
    int len = 0;
    uint64_t lru_seq = 0;
    int reclaimable_pages = 0;
    bool is_protected = false;
};

inline int total_reclaimable_unprotected_pages(const std::vector<PrefixEvictCandidate>& cands) {
    int pages = 0;
    for (const auto& c : cands) {
        if (!c.is_protected && c.len > 0 && c.reclaimable_pages > 0)
            pages += c.reclaimable_pages;
    }
    return pages;
}

// Exact count of physical pages freed if all unprotected prefix entries are evicted together.
// Unlike summing per-entry (refcount == 1) counts, this accounts for shared prefix pages held
// exclusively by multiple idle unprotected checkpoints (e.g. multi-turn checkpoints with refcount >= 2).
template <typename PagesFn>
inline int count_collective_reclaimable_pages(
    const std::vector<uint32_t>& refcount,
    size_t num_entries,
    const std::vector<bool>& is_protected,
    PagesFn&& get_pages) {
    const size_t cap = refcount.size();
    if (cap == 0 || num_entries == 0) return 0;
    std::vector<uint32_t> unprot_refs(cap, 0u);
    std::vector<uint32_t> touched;
    for (size_t i = 0; i < num_entries; ++i) {
        if (i < is_protected.size() && is_protected[i]) continue;
        const auto& pages = get_pages(i);
        for (uint32_t p : pages) {
            if (p >= cap) continue;
            if (unprot_refs[p] == 0u) touched.push_back(p);
            ++unprot_refs[p];
        }
    }
    int reclaimable = 0;
    for (uint32_t p : touched) {
        if (refcount[p] > 0u && unprot_refs[p] >= refcount[p]) {
            ++reclaimable;
        }
    }
    return reclaimable;
}

// Head-of-line pending admission decision for paged-KV mode.
// - Reject oversized prompts that can never fit in the pool instead of spinning.
// - When idle, admit a prompt that fits physically even if extra headroom exceeds the pool.
// - When active sessions hold pages, skip eviction if even full unprotected eviction cannot
//   satisfy total_required_free, avoiding per-tick prefix-cache thrash while waiting.
enum class PendingAdmissionDecision {
    kAdmit,
    kRejectOversized,
    kEvictThenAdmit,
    kWaitForCapacity,
};

inline PendingAdmissionDecision decide_pending_admission(
    bool paged_kv_enabled, int active_sessions, int total_pages_needed, int total_required_free,
    int page_capacity, int free_pages, int reclaimable_unprotected_pages) {
    if (!paged_kv_enabled) return PendingAdmissionDecision::kAdmit;
    if (total_pages_needed > page_capacity) return PendingAdmissionDecision::kRejectOversized;
    if (free_pages >= total_required_free) return PendingAdmissionDecision::kAdmit;
    if (active_sessions == 0) {
        if (total_required_free > page_capacity ||
            free_pages + reclaimable_unprotected_pages < total_required_free) {
            return PendingAdmissionDecision::kAdmit;
        }
        return PendingAdmissionDecision::kEvictThenAdmit;
    }
    if (free_pages + reclaimable_unprotected_pages < total_required_free) {
        return PendingAdmissionDecision::kWaitForCapacity;
    }
    return PendingAdmissionDecision::kEvictThenAdmit;
}

inline double prefix_value_score(int len, uint64_t lru_seq, uint64_t now_seq) {
    const double age = static_cast<double>((now_seq >= lru_seq) ? (now_seq - lru_seq + 1) : 1);
    return static_cast<double>(std::max(1, len)) / age;
}

inline double prefix_eviction_score(int len, uint64_t lru_seq, uint64_t now_seq, int reclaimable_pages) {
    return prefix_value_score(len, lru_seq, now_seq) /
           static_cast<double>(std::max(1, reclaimable_pages));
}

// Returns victim index or -1. require_reclaimable_pages=true is used for page-pressure eviction;
// false is used for metadata-slot replacement/publish comparison.
inline int choose_prefix_eviction_victim(const std::vector<PrefixEvictCandidate>& cands,
                                         bool require_reclaimable_pages) {
    uint64_t now_seq = 0;
    for (const auto& c : cands) {
        if (c.len > 0 && c.lru_seq > now_seq) now_seq = c.lru_seq;
    }
    int victim = -1;
    double best_score = 0.0;
    uint64_t best_lru = 0;
    for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
        const auto& c = cands[static_cast<size_t>(i)];
        if (c.len <= 0 || c.is_protected) continue;
        if (require_reclaimable_pages && c.reclaimable_pages <= 0) continue;
        const double score = require_reclaimable_pages
            ? prefix_eviction_score(c.len, c.lru_seq, now_seq, c.reclaimable_pages)
            : prefix_value_score(c.len, c.lru_seq, now_seq);
        if (victim < 0 || score < best_score ||
            (score == best_score && (c.lru_seq < best_lru ||
             (c.lru_seq == best_lru && i < victim)))) {
            victim = i;
            best_score = score;
            best_lru = c.lru_seq;
        }
    }
    return victim;
}

// The 16-entry sharded checkpoint bank must retain short active conversations
// even after a burst of long prompts. Page-pressure eviction is independent.
inline int choose_prefix_lru_metadata_victim(const std::vector<PrefixEvictCandidate>& cands) {
    int victim = -1;
    for (int i = 0; i < static_cast<int>(cands.size()); ++i) {
        const auto& c = cands[i];
        if (c.len <= 0 || c.is_protected) continue;
        if (victim < 0 || c.lru_seq < cands[victim].lru_seq) victim = i;
    }
    return victim;
}

// Roll back speculative page appends without mutating earlier committed entries.
template <typename DecRefFn>
inline void rollback_page_tail(std::vector<uint32_t>& pages, size_t old_count, DecRefFn&& dec_ref) {
    while (pages.size() > old_count) {
        dec_ref(pages.back());
        pages.pop_back();
    }
}

} // namespace nc
