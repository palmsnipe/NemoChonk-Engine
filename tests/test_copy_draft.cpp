#include "nc_copy_draft.h"
#include "nc_fused_multi.h"

#include <cstdio>
#include <cstdint>
#include <vector>

static_assert(nc::DRAFT_MAX_K + 1 == nc::TRUNK_MAX_ROWS, "trunk rows must fit max draft K + 1");
static_assert(nc::TRUNK_MAX_ROWS <= 32, "packed trunk row cap is 32");
static_assert(nc::FUSED_MULTI_MAX_B <= 8, "fused multi key packs B in 8 bits");

int main() {
    int failed = 0;
    auto expect = [&](const char* name, int got, int want) {
        if (got == want) return;
        std::printf("FAIL %s: got %d, want %d\n", name, got, want);
        ++failed;
    };
    auto expect_u64 = [&](const char* name, uint64_t got, uint64_t want) {
        if (got == want) return;
        std::printf("FAIL %s: got %llu, want %llu\n", name,
                    static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        ++failed;
    };
    using nc::long_copy_depth;
    //                                          limit lanes mtp k found match whole room
    expect("long",             long_copy_depth(7, 1, 3, 3, 7, 12, true, 100), 7);
    expect("shorter limit",    long_copy_depth(5, 1, 3, 3, 7, 12, true, 100), 5);
    expect("limit is clamped", long_copy_depth(99, 1, 3, 3, 99, 12, true, 100), 7);
    expect("off",              long_copy_depth(0, 1, 3, 3, 7, 12, true, 100), 3);
    expect("negative limit",   long_copy_depth(-1, 1, 3, 3, 7, 12, true, 100), 3);
    expect("two lanes",        long_copy_depth(7, 2, 3, 3, 7, 12, true, 100), 3);
    expect("lower --mtp",      long_copy_depth(7, 1, 2, 2, 7, 12, true, 100), 2);
    expect("not admitted",     long_copy_depth(7, 1, 3, 0, 7, 12, true, 100), 0);
    expect("cut by allocator", long_copy_depth(7, 1, 3, 2, 7, 12, true, 100), 2);
    expect("weak match",       long_copy_depth(7, 1, 3, 3, 7, 11, true, 100), 3);
    expect("last copy missed", long_copy_depth(7, 1, 3, 3, 7, 12, false, 100), 3);
    expect("few tokens left",  long_copy_depth(7, 1, 3, 3, 6, 12, true, 100), 3);
    expect("no room",          long_copy_depth(7, 1, 3, 3, 7, 12, true, 6), 3);
    expect("just enough room", long_copy_depth(7, 1, 3, 3, 7, 12, true, 7), 7);

    auto expect_bool = [&](const char* name, bool got, bool want) {
        expect(name, got ? 1 : 0, want ? 1 : 0);
    };

    // Copy cap policy: Flash+hierarchical copy allows K<=6 for every B (no old B<=2 gate).
    expect("copy cap flash hier B3", nc::copy_cap_max(true, true, 3, 6), 6);
    expect("copy cap flash hier B6", nc::copy_cap_max(true, true, 4, 6), 6);
    expect("copy cap env clamp low", nc::copy_cap_max(true, true, 3, 1), 3);
    expect("copy cap env clamp high", nc::copy_cap_max(true, true, 3, 99), 6);
    expect("copy cap no hier", nc::copy_cap_max(true, false, 3, 6), 3);
    expect("copy cap non-flash", nc::copy_cap_max(false, true, 3, 6), 3);

    // Deep copy promotion target: B=2..6, strong >=6-gram, K=4..6 within headroom.
    expect("deep promo B1", nc::deep_copy_promotion_target(1, 6, 6, 6), 0);
    expect("deep promo B7", nc::deep_copy_promotion_target(7, 6, 6, 6), 0);
    expect("deep promo weak", nc::deep_copy_promotion_target(3, 5, 6, 6), 0);
    expect("deep promo k3", nc::deep_copy_promotion_target(3, 8, 3, 6), 0);
    expect("deep promo kv3", nc::deep_copy_promotion_target(3, 8, 6, 3), 0);
    expect("deep promo B2 K6", nc::deep_copy_promotion_target(2, 8, 6, 6), 6);
    expect("deep promo B6 K4", nc::deep_copy_promotion_target(6, 6, 4, 6), 4);
    expect("deep promo headroom", nc::deep_copy_promotion_target(4, 8, 6, 5), 5);

    // r_cap default: 7B for B=2..3 (full copy headroom), min(32,5B) for B>=4; env override [2B,32].
    expect("rcap B2 default", nc::multi_r_cap(2, 0), 14);
    expect("rcap B3 default", nc::multi_r_cap(3, 0), 21);
    expect("rcap B4 default", nc::multi_r_cap(4, 0), 20);
    expect("rcap B6 default", nc::multi_r_cap(6, 0), 30);
    expect("rcap B8 default", nc::multi_r_cap(8, 0), 32);
    expect("rcap B2 env high", nc::multi_r_cap(2, 20), 20);
    expect("rcap B2 env cap32", nc::multi_r_cap(2, 99), 32);
    expect("rcap B3 env low", nc::multi_r_cap(3, 1), 6);
    expect("rcap B0", nc::multi_r_cap(0, 8), 0);

    // B2/B3 copy-heavy headroom: all-copy and 2-copy+GPU stay inside R<=32 and leave GPU K4 space.
    const int32_t copy2x6_all[8] = {6, 6, 0, 0, 0, 0, 0, 0};
    const int32_t copy1x6_mix[8] = {6, 0, 0, 0, 0, 0, 0, 0};
    expect("fused rmin B2 2copyK6", nc::fused_r_min(2, copy2x6_all, 0), 14);
    const int rmin_b2_mix = nc::fused_r_min(2, copy1x6_mix, 1);
    expect("rcap B2 mixed rmin", rmin_b2_mix, 9);
    expect("rcap B2 mixed rmax", nc::fused_r_max_branch(rmin_b2_mix, 1, nc::multi_r_cap(2, 0)), 12);
    const int32_t copy2x6_b3_mix[8] = {6, 6, 0, 0, 0, 0, 0, 0};
    const int rmin_b3_mix = nc::fused_r_min(3, copy2x6_b3_mix, 1);
    expect("rcap B3 mixed rmin", rmin_b3_mix, 16);
    expect("rcap B3 mixed rmax", nc::fused_r_max_branch(rmin_b3_mix, 1, nc::multi_r_cap(3, 0)), 19);
    const int32_t copy3x6_all[8] = {6, 6, 6, 0, 0, 0, 0, 0};
    expect("rcap B3 all-copy rmin", nc::fused_r_min(3, copy3x6_all, 0), 21);

    // Deep copy promotion planner: tool-header/close-think lanes still reserve 1 verify row.
    {
        nc::DeepCopyPromoLane tool{0, 0, 0, 0, true};
        expect("promo row tool", nc::deep_copy_row_count(tool), 1);
        nc::DeepCopyPromoLane active{5, 6, 8, 6, false};
        expect("promo row active", nc::deep_copy_row_count(active), 6);
        nc::DeepCopyPromoLane lanes[6] = {};
        for (int i = 0; i < 5; ++i) lanes[i] = nc::DeepCopyPromoLane{5, 6, 8, 6, false};
        lanes[5] = nc::DeepCopyPromoLane{0, 0, 0, 0, true};
        const int Rtot = nc::plan_deep_copy_promotions(6, lanes, 32, 32);
        expect("promo tool Rtot cap32", Rtot, 32);
        int promoted = 0, actual_rows = 0;
        for (int i = 0; i < 5; ++i) {
            if (lanes[i].used_k == 6) ++promoted;
            actual_rows += lanes[i].used_k + 1;
        }
        actual_rows += 1;
        expect("promo tool promotes one", promoted, 1);
        expect("promo tool actual rows", actual_rows, 32);
    }
    {
        nc::DeepCopyPromoLane lanes[2] = {
            {4, 6, 8, 6, false},
            {0, 0, 0, 0, true}, // close_think_next lane
        };
        const int Rtot = nc::plan_deep_copy_promotions(2, lanes, 32, 32);
        expect("promo close K6", lanes[0].used_k, 6);
        expect("promo close Rtot", Rtot, 8);
    }
    {
        // All-copy B4 may use the full packed-row cap (28 <= 32) although planned r_cap is 20.
        nc::DeepCopyPromoLane lanes[4] = {
            {4, 6, 8, 6, false}, {4, 6, 8, 6, false},
            {4, 6, 8, 6, false}, {4, 6, 8, 6, false},
        };
        const int Rtot = nc::plan_deep_copy_promotions(4, lanes, 20, 32);
        expect("promo all-copy B4 Rtot", Rtot, 28);
        for (int i = 0; i < 4; ++i) expect("promo all-copy B4 K6", lanes[i].used_k, 6);
    }
    {
        // Mixed B4 stays within planned r_cap 20 so GPU lanes keep headroom.
        nc::DeepCopyPromoLane lanes[4] = {
            {4, 6, 8, 6, false}, {4, 6, 8, 6, false},
            {4, 6, 8, 6, false}, {1, 0, 0, 6, false},
        };
        const int Rtot = nc::plan_deep_copy_promotions(4, lanes, 20, 32);
        expect("promo mixed B4 Rtot", Rtot, 19);
        expect("promo mixed B4 cap", nc::deep_copy_promotion_row_cap(4, false, 20, 32), 20);
        expect("promo all-copy cap32", nc::deep_copy_promotion_row_cap(4, true, 20, 32), 32);
        expect("promo all-copy cap16", nc::deep_copy_promotion_row_cap(4, true, 20, 16), 16);
    }

    // Graph cache keys ignore runtime copy_total_k/gpu_lanes/greedy_mask and split roots ignore B/R.
    {
        const int32_t copy_a[8] = {6, 0, 4, 0, 0, 0, 0, 0};
        const int32_t copy_b[8] = {3, 5, 0, 2, 0, 0, 0, 0};
        const int32_t gpu_a[8]  = {1, 3, 0, 0, 0, 0, 0, 0};
        const int32_t gpu_b[8]  = {2, 0, 3, 1, 0, 0, 0, 0};
        nc::FusedMultiGraphKeyInput s1{};
        s1.split_trunk = true; s1.B = 2; s1.m_gpu = 2; s1.max_local_k = 1024;
        s1.r_min = 14; s1.r_max_branch = 17; s1.allow_multi_k4 = true;
        s1.use_draft = false; s1.long_ctx = false;
        s1.copy_total_k = copy_a; s1.gpu_lanes = gpu_a; s1.greedy_mask = 0u;
        nc::FusedMultiGraphKeyInput s2 = s1;
        s2.B = 4; s2.r_min = 9; s2.r_max_branch = 12;
        s2.copy_total_k = copy_b; s2.gpu_lanes = gpu_b; s2.greedy_mask = 0x5u;
        expect_u64("split root key stable runtime/B/R",
                   nc::fused_multi_root_graph_key(s1), nc::fused_multi_root_graph_key(s2));
        nc::FusedMultiGraphKeyInput s3 = s2;
        s3.m_gpu = 3;
        expect_bool("split root key m_gpu changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.max_local_k = 2048;
        expect_bool("split root key kloc changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.allow_multi_k4 = false;
        expect_bool("split root key k4 changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.use_draft = true;
        expect_bool("split root key draft changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.long_ctx = true;
        expect_bool("split root key long changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);

        nc::FusedMultiGraphKeyInput n1 = s1;
        n1.split_trunk = false;
        nc::FusedMultiGraphKeyInput n2 = n1;
        n2.copy_total_k = copy_b; n2.gpu_lanes = gpu_b; n2.greedy_mask = 0x5u;
        expect_u64("nonsplit root key stable runtime",
                   nc::fused_multi_root_graph_key(n1), nc::fused_multi_root_graph_key(n2));
        nc::FusedMultiGraphKeyInput n3 = n2;
        n3.B = 3;
        expect_bool("nonsplit root key B changes",
                    nc::fused_multi_root_graph_key(n3) != nc::fused_multi_root_graph_key(n1), true);
        n3 = n2; n3.r_min = 15;
        expect_bool("nonsplit root key rmin changes",
                    nc::fused_multi_root_graph_key(n3) != nc::fused_multi_root_graph_key(n1), true);
        n3 = n2; n3.r_max_branch = 18;
        expect_bool("nonsplit root key rmax changes",
                    nc::fused_multi_root_graph_key(n3) != nc::fused_multi_root_graph_key(n1), true);

        expect_u64("trunk key stable",
                   nc::fused_trunk_graph_key(3, 19, false), nc::fused_trunk_graph_key(3, 19, false));
        expect_bool("trunk key B changes",
                    nc::fused_trunk_graph_key(2, 19, false) != nc::fused_trunk_graph_key(3, 19, false), true);
        expect_bool("trunk key R changes",
                    nc::fused_trunk_graph_key(3, 20, false) != nc::fused_trunk_graph_key(3, 19, false), true);
        expect_bool("trunk key long changes",
                    nc::fused_trunk_graph_key(3, 19, true) != nc::fused_trunk_graph_key(3, 19, false), true);
        expect_bool("root/trunk key domains differ",
                    nc::fused_trunk_graph_key(2, 14, false) != nc::fused_multi_root_graph_key(s1), true);
    }

    // Fused trunk row range/branch bounds for copy + GPU mixed lanes.
    const int32_t mix_copy[8] = {6, 0, 4, 0, 0, 0, 0, 0};
    const int mix_rmin = nc::fused_r_min(3, mix_copy, 1); // (6+1)+(1+1)+(4+1)=14
    expect("fused rmin mixed", mix_rmin, 14);
    expect("fused rmax mixed", nc::fused_r_max_branch(mix_rmin, 1, 20), 17);
    expect("fused rmax mixed k4off", nc::fused_r_max_branch(mix_rmin, 1, 20, false), 16);
    expect("fused rmax gpu B4 k4off", nc::fused_r_max_branch(8, 4, 20, false), 16);
    expect("fused rmax gpu B4 k4on", nc::fused_r_max_branch(8, 4, 20, true), 17);
    expect("fused branch count", nc::fused_branch_count(mix_rmin, 17), 4);
    expect("fused branch empty", nc::fused_branch_count(10, 9), 0);
    const int32_t gpu_only[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int rmin6 = nc::fused_r_min(6, gpu_only, 6);
    expect("fused rmin gpu B6", rmin6, 12);
    expect("fused rmax gpu B6", nc::fused_r_max_branch(rmin6, 6, 30), 25);
    expect("fused rmax cap32", nc::fused_r_max_branch(rmin6, 8, 32), 29);

    // Host fail-closed validation of device chosen total K (copy exact, GPU within cap, R in branch range).
    const int32_t chosen_mix_ok[8]   = {6, 2, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_bad_k[8] = {5, 2, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_bad_g[8] = {6, 5, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_low_r[8] = {4, 1, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_hi_r[8]  = {6, 3, 4, 0, 0, 0, 0, 0};
    expect_bool("chosen contract ok", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_ok, 3, 14, 17), true);
    expect_bool("chosen contract copy mismatch", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_bad_k, 3, 14, 17), false);
    expect_bool("chosen contract gpu cap", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_bad_g, 3, 14, 18), false);
    expect_bool("chosen contract low R", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_low_r, 3, 14, 17), false);
    expect_bool("chosen contract high R", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_hi_r, 3, 14, 15), false);
    const int32_t copy_bad[8] = {7, 0, 4, 0, 0, 0, 0, 0};
    expect_bool("chosen contract copy k range", nc::fused_chosen_contract_ok(3, copy_bad, chosen_mix_ok, 3, 14, 17), false);
    const int32_t copy_neg[8] = {-1, 0, 4, 0, 0, 0, 0, 0};
    expect_bool("chosen contract negative copy plan", nc::fused_chosen_contract_ok(3, copy_neg, chosen_mix_ok, 3, 14, 17), false);
    expect_bool("chosen contract bad B", nc::fused_chosen_contract_ok(1, mix_copy, chosen_mix_ok, 3, 14, 17), false);

    // Exact/worst-case pair gate: only sparse-prefix rows count; pure copy rows add zero.
    expect_bool("pair B5 K4 20480", nc::pair_gate_ok(20, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair worst 27648", nc::pair_gate_ok(27, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair exact cap", nc::pair_gate_ok(32, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair over cap", nc::pair_gate_ok(33, 1024, nc::DIST_MAX_PAIRS_CAP), false);
    expect_bool("pair B2 K6 K2048", nc::pair_gate_ok(12, 2048, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair pure copy zero", nc::pair_gate_ok(0, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair bad input", nc::pair_gate_ok(1, 0, nc::DIST_MAX_PAIRS_CAP), false);
    expect_bool("pair negative", nc::pair_gate_ok(-1, 1024, nc::DIST_MAX_PAIRS_CAP), false);

    // RDMA gather slot byte bound: 16 B header + 32 B/summary per row + 8 B/pair <= 2 MiB.
    const size_t slot_cap = 2ULL * 1024ULL * 1024ULL;
    expect_bool("rdma bytes R32 cap32768", nc::rdma_verify_pair_bytes_ok(32, 32768, slot_cap), true);
    expect_bool("rdma bytes exact 40B header", nc::rdma_verify_pair_bytes_ok(1, (slot_cap - 48) / 8, slot_cap), true);
    expect_bool("rdma bytes over", nc::rdma_verify_pair_bytes_ok(1, (slot_cap - 48) / 8 + 1, slot_cap), false);
    expect_bool("rdma bytes R0", nc::rdma_verify_pair_bytes_ok(0, 1, slot_cap), false);
    expect_bool("rdma bytes negative", nc::rdma_verify_pair_bytes_ok(4, -1, slot_cap), false);

    // Trunk score stride aligns down to 16 and never overflows score_cap.
    const int64_t score_cap = 64LL * 1048576LL;
    const int stride = nc::trunk_score_stride_for(score_cap, 32);
    expect_bool("score stride aligned", stride > 0 && (stride % 16) == 0, true);
    expect_bool("score stride fits", static_cast<int64_t>(stride) * 32 <= score_cap, true);
    expect("score stride invalid R", nc::trunk_score_stride_for(score_cap, 33), 0);
    expect("score stride zero cap", nc::trunk_score_stride_for(0, 32), 0);

    // Descriptor/proposal bound: highest slot index (B-1)*6+5 must be < max_props.
    expect_bool("desc B6 props36", nc::desc_layout_ok(6, 36), true);
    expect_bool("desc B6 props35", nc::desc_layout_ok(6, 35), false);
    expect_bool("desc B8 props48", nc::desc_layout_ok(8, 48), true);
    expect_bool("desc B8 props47", nc::desc_layout_ok(8, 47), false);
    expect_bool("desc B0", nc::desc_layout_ok(0, 36), false);

    // GDP K<=6 layout invariant: ring8/replay6 exact fit; K7 needs spec>=7.
    expect_bool("gdp K6 prod", nc::gdp_k_layout_ok(nc::MVP_GDP_RING_SLOTS, nc::MVP_GDP_SPEC_MAX, 6), true);
    expect_bool("gdp K7 no spec", nc::gdp_k_layout_ok(nc::MVP_GDP_RING_SLOTS, nc::MVP_GDP_SPEC_MAX, 7), false);
    expect_bool("gdp K7 ring8 spec7", nc::gdp_k_layout_ok(8, 7, 7), true);
    expect_bool("gdp K0", nc::gdp_k_layout_ok(8, 6, 0), false);

    // Strengthened KvPagePool invariant checks: refcount/free-list/bounds/duplicate refs.
    {
        std::vector<uint32_t> ref = {1u, 2u, 0u};
        std::vector<uint32_t> free_list = {2u};
        std::vector<std::vector<uint32_t>> slots = {{0u}, {1u}};
        expect_bool("kv valid", nc::kv_pool_invariants_ok(3, ref, free_list, slots), true);

        auto ref_dup_free = ref;
        auto free_dup = std::vector<uint32_t>{2u, 2u};
        expect_bool("kv dup free", nc::kv_pool_invariants_ok(3, ref_dup_free, free_dup, slots), false);

        auto ref_free_nonzero = ref;
        auto free_bad_ref = std::vector<uint32_t>{1u};
        expect_bool("kv free nonzero ref", nc::kv_pool_invariants_ok(3, ref_free_nonzero, free_bad_ref, slots), false);

        auto free_oob = std::vector<uint32_t>{3u};
        expect_bool("kv free oob", nc::kv_pool_invariants_ok(3, ref, free_oob, slots), false);

        auto slots_oob = std::vector<std::vector<uint32_t>>{{3u}, {1u}};
        expect_bool("kv slot oob", nc::kv_pool_invariants_ok(3, ref, free_list, slots_oob), false);

        auto slots_zero = std::vector<std::vector<uint32_t>>{{2u}, {1u}};
        expect_bool("kv slot refcount0", nc::kv_pool_invariants_ok(3, ref, free_list, slots_zero), false);

        auto slots_dup = std::vector<std::vector<uint32_t>>{{1u, 1u}, {0u}};
        expect_bool("kv slot dup", nc::kv_pool_invariants_ok(3, ref, free_list, slots_dup), false);

        auto ref_over = std::vector<uint32_t>{1u, 1u, 0u};
        auto slots_over = std::vector<std::vector<uint32_t>>{{0u, 1u}, {1u}};
        expect_bool("kv slot refs>refcount", nc::kv_pool_invariants_ok(3, ref_over, free_list, slots_over), false);

        auto ref_bad_size = std::vector<uint32_t>{1u, 0u};
        expect_bool("kv ref size mismatch", nc::kv_pool_invariants_ok(3, ref_bad_size, free_list, slots), false);

        auto free_missing = std::vector<uint32_t>{};
        expect_bool("kv active+free mismatch", nc::kv_pool_invariants_ok(3, ref, free_missing, slots), false);

        expect_bool("kv empty cap", nc::kv_pool_invariants_ok(0, std::vector<uint32_t>{}, std::vector<uint32_t>{}, std::vector<std::vector<uint32_t>>{}), true);
    }

    if (!failed) std::puts("copy draft: ok");
    return failed != 0;
}
