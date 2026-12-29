#pragma once

#include <algorithm>
#include <cstddef>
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

} // namespace nc
