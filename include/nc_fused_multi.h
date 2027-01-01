#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nc {

// Shared draft/verify layout contract.
// Production copy/hybrid total K is capped at 6 (GDP ring8/replay6 are an exact fit for K<=6).
// K=7 needs GDP_SPEC_MAX>=7 plus descriptor/verify/window extension; ring8 is sufficient for T=8.
inline constexpr int DRAFT_MAX_K        = 6;
inline constexpr int DRAFT_PROP_STRIDE  = 6;
inline constexpr int TRUNK_MAX_ROWS     = 7;
inline constexpr int DRAFT_WIN_STRIDE   = 8;
inline constexpr int FUSED_MULTI_MAX_B  = 8;
inline constexpr int DIST_MAX_PAIRS_CAP = 32768;
// Mirrors SequenceState::GDP_RING_SLOTS / GDP_SPEC_MAX; locked by static_assert in nc_types.h/engine.cu.
inline constexpr int MVP_GDP_RING_SLOTS = 8;
inline constexpr int MVP_GDP_SPEC_MAX   = 6;

enum class CopyDraftKind : uint8_t {
    None = 0,
    Pure = 1,   // g=0, rows 1..k are Dirac copy
    Hybrid = 2, // g>0 GPU prefix, g+1..k anchored copy suffix
};

// Copy cap policy: Flash + hierarchical copy allows the configured copy ceiling on every batch size.
// The old B<=2 gate hid K=4..6 copies for B=3..6.
inline int copy_cap_max(bool is_flash_tp, bool hier_copy, int max_mtp_k, int env_copy_max_k) {
    if (!is_flash_tp || !hier_copy) return max_mtp_k;
    int env_k = std::max(3, std::min(DRAFT_MAX_K, env_copy_max_k));
    return std::max(max_mtp_k, env_k);
}

// r_cap default: B=2..3 need full 7-row-per-lane copy headroom (14/21 rows) so two copy lanes can
// promote K=6 and mixed 1-2 copy + GPU lanes keep their K3/K4 headroom; B>=4 stays at 5*B capped 32.
// Env override stays clamped to [2B,32] after removing the old 4B upper clamp.
inline int multi_r_cap(int B, int env_rcap) {
    if (B <= 0) return 0;
    int def = (B <= 3) ? std::min(32, 7 * B) : std::min(32, 5 * B);
    if (env_rcap > 0) return std::max(2 * B, std::min(32, env_rcap));
    return def;
}

// Deep copy promotion policy: strong >=6-gram suffix matches on B=2..6 may extend pure copy K to 4..6,
// bounded by the planned copy depth, the 6-token draft ceiling, and KV/row headroom.
inline int deep_copy_promotion_target(int B, int match_len, int copy_k, int kv_headroom) {
    if (B < 2 || B > 6 || match_len < 6 || copy_k < 4 || kv_headroom < 4) return 0;
    return std::min({copy_k, DRAFT_MAX_K, kv_headroom});
}

// Row-budget input for deep copy promotion. Tool-header/close-think lanes are zeroed to used_k=0
// later but still emit one K=0 verify row, so they must reserve 1 row instead of being skipped.
struct DeepCopyPromoLane {
    int  used_k;
    int  copy_k;
    int  match_len;
    int  kv_headroom;
    bool tool_or_close;
};

inline int deep_copy_row_count(const DeepCopyPromoLane& lane) {
    return lane.tool_or_close ? 1 : (lane.used_k + 1);
}

// Promotion row cap: all-copy batches bypass fused multi and have no GPU lanes to starve, so they
// may use the full packed-row cap (clamped <=32). Mixed batches stay within planned r_cap and cap.
inline int deep_copy_promotion_row_cap(int B, bool all_copy, int planned_rcap, int max_packed_rows) {
    (void)B;
    const int packed = std::max(0, std::min(32, max_packed_rows));
    if (all_copy) return packed;
    return std::max(0, std::min(packed, planned_rcap));
}

// Deterministic host planner for B=2..6 deep copy promotion. Updates lane.used_k in place and
// returns the final accounted total rows (including 1-row tool-header/close-think lanes).
inline int plan_deep_copy_promotions(int B, DeepCopyPromoLane* lanes,
                                     int planned_rcap, int max_packed_rows) {
    if (!lanes || B <= 0) return 0;
    int Rtot = 0;
    bool all_copy = true;
    std::vector<int> order;
    order.reserve(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        auto& lane = lanes[b];
        if (lane.tool_or_close) {
            Rtot += 1; // used_k is zeroed later, but the lane still emits one verify row
            continue;
        }
        if (!(lane.used_k > 0 && lane.copy_k > 0)) all_copy = false;
        Rtot += lane.used_k + 1;
        if (lane.used_k > 0 && lane.copy_k > 0) order.push_back(b);
    }
    const int cap = deep_copy_promotion_row_cap(B, all_copy, planned_rcap, max_packed_rows);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (lanes[a].match_len != lanes[b].match_len)
            return lanes[a].match_len > lanes[b].match_len;
        return a < b;
    });
    for (int b : order) {
        auto& lane = lanes[b];
        const int target = deep_copy_promotion_target(
            B, lane.match_len, lane.copy_k, lane.kv_headroom);
        if (target <= lane.used_k) continue;
        const int delta = target - lane.used_k;
        if (Rtot + delta <= cap) {
            lane.used_k = target;
            Rtot += delta;
        }
    }
    return Rtot;
}

// Total fused trunk rows range: copy lanes have fixed total K; GPU lanes start at K=1 and may add
// up to 2*K via d1/d2 plus one d3 K=4 promotion.
inline int fused_r_min(int B, const int32_t* copy_total_k, int m_gpu) {
    int r = 0;
    for (int b = 0; b < B; ++b) {
        if (copy_total_k && copy_total_k[b] > 0) r += copy_total_k[b] + 1;
        else r += 2; // GPU lane baseline K=1 => 2 rows
    }
    (void)m_gpu;
    return r;
}

inline int fused_r_max_branch(int r_min, int m_gpu, int r_cap, bool allow_multi_k4 = true) {
    return std::min({32, r_cap, r_min + 2 * m_gpu + (allow_multi_k4 ? 1 : 0)});
}

inline int fused_branch_count(int r_min, int r_max) {
    return (r_max >= r_min) ? (r_max - r_min + 1) : 0;
}

// Stable CUDA graph cache keys. Runtime fields (copy_total_k, gpu_lanes, greedy_mask) are uploaded
// in d_multi_cfg and read from device memory on every replay, so they must not multiply graph
// cache entries. Split-trunk root graphs depend only on capture-shape flags; trunk graphs are
// shared by (B, R, long_ctx) across every root/batch composition.
struct FusedMultiGraphKeyInput {
    bool     split_trunk;
    int      B;
    int      m_gpu;
    int      max_local_k;
    int      r_min;
    int      r_max_branch;
    bool     allow_multi_k4;
    bool     use_draft;
    bool     long_ctx;
    const int32_t* copy_total_k; // runtime-only, not folded into the key
    const int32_t* gpu_lanes;    // runtime-only, not folded into the key
    uint32_t greedy_mask;        // runtime-only, not folded into the key
};

inline uint64_t fused_multi_root_graph_key(const FusedMultiGraphKeyInput& in) {
    // Domain tags stay disjoint from the B=1 fused key tag (4ULL<<60) and trunk key tag (7ULL<<60).
    uint64_t k = in.split_trunk ? (5ULL << 60) : (6ULL << 60);
    k |= static_cast<uint64_t>(in.m_gpu & 0xFF);
    k |= static_cast<uint64_t>(in.max_local_k & 0xFFFF) << 8;
    if (!in.split_trunk) {
        k |= static_cast<uint64_t>(in.B & 0xFF) << 24;
        k |= static_cast<uint64_t>(in.r_min & 0xFF) << 32;
        k |= static_cast<uint64_t>(in.r_max_branch & 0xFF) << 40;
    }
    k |= static_cast<uint64_t>(in.allow_multi_k4 ? 1u : 0u) << 48;
    k |= static_cast<uint64_t>(in.use_draft ? 1u : 0u) << 49;
    k |= static_cast<uint64_t>(in.long_ctx ? 1u : 0u) << 50;
    return k;
}

inline uint64_t fused_trunk_graph_key(int B, int R, bool long_ctx) {
    return (7ULL << 60) |
           static_cast<uint64_t>(B & 0xFF) |
           (static_cast<uint64_t>(R & 0xFF) << 8) |
           (static_cast<uint64_t>(long_ctx ? 1u : 0u) << 16);
}

static_assert((4ULL << 60) != (5ULL << 60) && (5ULL << 60) != (6ULL << 60) &&
              (6ULL << 60) != (7ULL << 60), "graph cache key domain tags must be disjoint");
static_assert(TRUNK_MAX_ROWS <= 32 && DRAFT_MAX_K + 1 == TRUNK_MAX_ROWS,
              "packed trunk row bound must cover max draft depth + 1");

// Host fail-closed check of the device-written chosen total K array: copy lanes must keep their
// fixed planned total K, GPU lanes must stay within the runtime GPU cap, and total R must hit a
// captured trunk branch in [r_min, r_max].
inline bool fused_chosen_contract_ok(int B, const int32_t* copy_total_k,
                                     const int32_t* chosen_total_k, int gpu_k_cap,
                                     int r_min, int r_max) {
    if (B < 2 || B > FUSED_MULTI_MAX_B || !copy_total_k || !chosen_total_k ||
        gpu_k_cap < 1 || gpu_k_cap > DRAFT_MAX_K || r_min < 1 || r_max < r_min) {
        return false;
    }
    int R = 0;
    for (int b = 0; b < B; ++b) {
        const int k = chosen_total_k[b];
        const int ck = copy_total_k[b];
        if (k < 1 || k > DRAFT_MAX_K || ck < 0 || ck > DRAFT_MAX_K) return false;
        if (ck > 0) {
            if (k != ck) return false;
        } else if (k > gpu_k_cap) {
            return false;
        }
        R += k + 1;
    }
    return R >= r_min && R <= r_max;
}

// Exact/worst-case sparse pair gate: only sparse-prefix GPU rows produce pairs; pure copy rows (k_sparse=0) do not.
inline bool pair_gate_ok(int worst_sparse_lane_rows, int max_local_k, int cap) {
    if (worst_sparse_lane_rows < 0 || max_local_k <= 0 || cap <= 0) return false;
    return static_cast<int64_t>(worst_sparse_lane_rows) * static_cast<int64_t>(max_local_k) <=
           static_cast<int64_t>(cap);
}

inline bool rdma_verify_pair_bytes_ok(int R, int max_p, size_t slot_cap) {
    if (R <= 0 || max_p < 0) return false;
    const size_t header = 16u + static_cast<size_t>(R) * 32u; // RdmaVerifySummary is 32 B
    if (header >= slot_cap) return false;
    return static_cast<size_t>(max_p) * 8u <= slot_cap - header;
}

inline bool gdp_k_layout_ok(int ring_slots, int spec_max, int k_max) {
    if (ring_slots <= 0 || spec_max <= 0 || k_max <= 0) return false;
    // K drafts => T=K+1 conv rows written into the ring and K SSM replay records (t=1..K).
    // Ring8/spec6 fit K=6; K=7 needs spec>=7 (ring8 already suffices for T=8); K=8 needs ring>=9.
    return ring_slots >= k_max + 1 && spec_max >= k_max;
}

inline int trunk_score_stride_for(int64_t score_cap, int r_max) {
    if (r_max <= 0 || r_max > 32 || score_cap <= 0) return 0;
    return static_cast<int>((score_cap / r_max) & ~int64_t(15));
}

inline bool desc_layout_ok(int B, int max_props) {
    if (B <= 0 || B > FUSED_MULTI_MAX_B || max_props <= 0) return false;
    // Highest proposal slot is (B-1)*DRAFT_PROP_STRIDE + (DRAFT_MAX_K-1).
    return (B - 1) * DRAFT_PROP_STRIDE + (DRAFT_MAX_K - 1) < max_props;
}

// Strong invariant check shared by KvPagePool::verify_invariants() and host tests.
template <typename RefVec, typename FreeVec, typename SlotVec>
inline bool kv_pool_invariants_ok(int page_capacity,
                                  const RefVec& refcount,
                                  const FreeVec& free_list,
                                  const SlotVec& slot_pages) {
    if (page_capacity <= 0) return true;
    if (static_cast<int>(refcount.size()) != page_capacity) return false;

    std::vector<uint8_t> seen_free(static_cast<size_t>(page_capacity), 0u);
    for (uint32_t phys : free_list) {
        if (phys >= static_cast<uint32_t>(page_capacity)) return false;
        if (seen_free[phys]) return false;
        if (refcount[phys] != 0u) return false;
        seen_free[phys] = 1u;
    }

    int active_cnt = 0;
    for (int i = 0; i < page_capacity; ++i) {
        if (refcount[static_cast<size_t>(i)] > 0u) active_cnt++;
    }
    if (active_cnt + static_cast<int>(free_list.size()) != page_capacity) return false;

    std::vector<int> slot_refs(static_cast<size_t>(page_capacity), 0);
    std::vector<uint8_t> seen_in_slot(static_cast<size_t>(page_capacity), 0u);
    for (const auto& sp : slot_pages) {
        std::fill(seen_in_slot.begin(), seen_in_slot.end(), 0u);
        for (uint32_t phys : sp) {
            if (phys >= static_cast<uint32_t>(page_capacity)) return false;
            if (refcount[phys] == 0u) return false;
            if (seen_in_slot[phys]) return false; // duplicate physical page inside one slot
            seen_in_slot[phys] = 1u;
            slot_refs[phys]++;
        }
    }
    for (int i = 0; i < page_capacity; ++i) {
        if (slot_refs[static_cast<size_t>(i)] > static_cast<int>(refcount[static_cast<size_t>(i)])) return false;
    }
    return true;
}

} // namespace nc
