#include "nc_fitq2_knobs.h"
#include "nc_config.h"

#include <cstdio>
#include <string>

int main() {
    int failed = 0;
    auto expect = [&](const char* name, long long got, long long want) {
        if (got == want) return;
        std::printf("FAIL %s: got %lld, want %lld\n", name, got, want);
        ++failed;
    };
    auto expect_str = [&](const char* name, bool got, bool want) {
        if (got == want) return;
        std::printf("FAIL %s: got %d, want %d\n", name, got ? 1 : 0, want ? 1 : 0);
        ++failed;
    };

    // Split-K table: TP2 K=5632 shapes (max_sk=22, no cap).
    expect("sk N2816 M>8 ->3", nc::choose_decode_n128_split_k(2816, 5632, 9), 3);
    expect("sk N2816 M16 ->3", nc::choose_decode_n128_split_k(2816, 5632, 16), 3);
    expect("sk N2816 M<=8 ->1", nc::choose_decode_n128_split_k(2816, 5632, 8), 1);
    expect("sk N3584 M>8 ->3", nc::choose_decode_n128_split_k(3584, 5632, 9), 3);
    expect("sk N3584 M<=8 ->1", nc::choose_decode_n128_split_k(3584, 5632, 4), 1);

    // Boundary n_blk = 16, 17, 32, 33 for both M buckets.
    expect("sk blk16 M>8 ->4", nc::choose_decode_n128_split_k(16 * 128, 5632, 9), 4);
    expect("sk blk16 M<=8 ->2", nc::choose_decode_n128_split_k(16 * 128, 5632, 8), 2);
    expect("sk blk17 M>8 ->3", nc::choose_decode_n128_split_k(17 * 128, 5632, 9), 3);
    expect("sk blk17 M<=8 ->1", nc::choose_decode_n128_split_k(17 * 128, 5632, 8), 1);
    expect("sk blk32 M>8 ->3", nc::choose_decode_n128_split_k(32 * 128, 5632, 9), 3);
    expect("sk blk32 M<=8 ->1", nc::choose_decode_n128_split_k(32 * 128, 5632, 8), 1);
    expect("sk blk33 M>8 ->2", nc::choose_decode_n128_split_k(33 * 128, 5632, 9), 2);
    expect("sk blk33 M<=8 ->1", nc::choose_decode_n128_split_k(33 * 128, 5632, 8), 1);

    // Preserved table entries and n_blk=72.
    expect("sk blk8 M>8 ->6", nc::choose_decode_n128_split_k(8 * 128, 5632, 9), 6);
    expect("sk blk8 M<=8 ->4", nc::choose_decode_n128_split_k(8 * 128, 5632, 8), 4);
    expect("sk blk9 M>8 ->4", nc::choose_decode_n128_split_k(9 * 128, 5632, 9), 4);
    expect("sk blk9 M<=8 ->2", nc::choose_decode_n128_split_k(9 * 128, 5632, 8), 2);
    expect("sk blk48 M>8 ->2", nc::choose_decode_n128_split_k(48 * 128, 5632, 9), 2);
    expect("sk blk48 M<=8 ->1", nc::choose_decode_n128_split_k(48 * 128, 5632, 8), 1);
    expect("sk blk64 M>8 ->1", nc::choose_decode_n128_split_k(64 * 128, 5632, 9), 1);
    expect("sk blk64 M<=8 ->2", nc::choose_decode_n128_split_k(64 * 128, 5632, 8), 2);
    expect("sk blk72 M>8 ->1", nc::choose_decode_n128_split_k(72 * 128, 5632, 9), 1);
    expect("sk blk72 M<=8 ->2", nc::choose_decode_n128_split_k(72 * 128, 5632, 8), 2);
    expect("sk blk96 M<=8 ->2", nc::choose_decode_n128_split_k(96 * 128, 5632, 8), 2);
    expect("sk blk97 M<=8 ->1", nc::choose_decode_n128_split_k(97 * 128, 5632, 8), 1);
    expect("sk blk120 M<=8 ->1", nc::choose_decode_n128_split_k(120 * 128, 5632, 8), 1);

    // Guards and max_sk cap.
    expect("sk N<=0", nc::choose_decode_n128_split_k(0, 5632, 1), 1);
    expect("sk N64 ->blk0", nc::choose_decode_n128_split_k(64, 5632, 1), 1);
    expect("sk Nneg", nc::choose_decode_n128_split_k(-256, 5632, 1), 1);
    expect("sk blk>512", nc::choose_decode_n128_split_k(513 * 128, 5632, 9), 1);
    expect("sk K<4 blks", nc::choose_decode_n128_split_k(1024, 3 * 128, 9), 1);
    expect("sk K<4 blks small", nc::choose_decode_n128_split_k(128, 256, 9), 1);
    expect("sk K1blk", nc::choose_decode_n128_split_k(128, 128, 9), 1);
    expect("sk cap n_kb4 M>8", nc::choose_decode_n128_split_k(128, 512, 9), 2);
    expect("sk cap n_kb4 M<=8", nc::choose_decode_n128_split_k(128, 512, 8), 2);
    expect("sk cap n_kb5 M>8", nc::choose_decode_n128_split_k(1024, 640, 9), 2);
    expect("sk cap n_kb6 M>8", nc::choose_decode_n128_split_k(1024, 768, 9), 3);
    expect("sk cap n_kb6 M<=8", nc::choose_decode_n128_split_k(1024, 768, 8), 3);

    // Node priority policy.
    expect_str("node default world4 on", nc::parse_graph_node_prio_env(nullptr, 4), true);
    expect_str("node default world2 on", nc::parse_graph_node_prio_env(nullptr, 2), true);
    expect_str("node env0 world4 off", nc::parse_graph_node_prio_env("0", 4), false);
    expect_str("node env0 world2 off", nc::parse_graph_node_prio_env("0", 2), false);
    expect_str("node env1 world2 on", nc::parse_graph_node_prio_env("1", 2), true);
    expect_str("node env2 world4 on", nc::parse_graph_node_prio_env("2", 4), true);
    expect("node prio max_t default tp2", nc::graph_node_prio_max_t_default(2), 32);
    expect("node prio max_t default tp4", nc::graph_node_prio_max_t_default(4), 16);

    expect_str("gate tp2 fitq2 T9 env1", nc::graph_node_prio_gate(2, true, 9, true), true);
    expect_str("gate tp2 fitq2 T16 env1", nc::graph_node_prio_gate(2, true, 16, true), true);
    expect_str("gate tp2 fitq2 T8 env1", nc::graph_node_prio_gate(2, true, 8, true), false);
    expect_str("gate tp2 fitq2 T17 env1", nc::graph_node_prio_gate(2, true, 17, true), false);
    expect_str("gate tp2 fitq2 T9 env0", nc::graph_node_prio_gate(2, true, 9, false), false);
    expect_str("gate tp2 nonfitq2", nc::graph_node_prio_gate(2, false, 9, true), false);
    expect_str("gate tp4 fitq2 T9 env1", nc::graph_node_prio_gate(4, true, 9, true), true);
    expect_str("gate tp1 fitq2", nc::graph_node_prio_gate(1, true, 9, true), false);
    expect_str("gate tp3 fitq2", nc::graph_node_prio_gate(3, true, 9, true), false);
    expect_str("gate min/max override", nc::graph_node_prio_gate(2, true, 8, true, 5, 8), true);
    expect_str("gate min/max override out", nc::graph_node_prio_gate(2, true, 9, true, 5, 8), false);
    expect_str("gate bad min>max", nc::graph_node_prio_gate(2, true, 9, true, 10, 9), false);

    expect("expected_low 36 moe", nc::expected_low_moe_nodes_for_graph(36), 72);
    expect("expected_low 1 moe", nc::expected_low_moe_nodes_for_graph(1), 2);
    expect("expected_low 0 moe", nc::expected_low_moe_nodes_for_graph(0), 0);
    expect("expected_low neg", nc::expected_low_moe_nodes_for_graph(-3), 0);

    // Count MoE blocks from parse_layer_pattern (engine uses parsed block_specs).
    auto count_moe_blocks = [](const std::string& pattern) {
        int n = 0;
        for (const auto& b : nc::parse_layer_pattern(pattern)) {
            if (b.ffn == nc::FfnType::MOE) ++n;
        }
        return n;
    };
    // Flash-shaped: 40 GDP + 12 SMQA = 52 blocks, 36 MoE + 4 dense.
    std::string flash_pattern;
    for (int i = 0; i < 36; ++i) flash_pattern += "ME";
    for (int i = 0; i < 4; ++i) flash_pattern += "M-";
    for (int i = 0; i < 12; ++i) flash_pattern += "*";
    const int flash_moe_blocks = count_moe_blocks(flash_pattern);
    expect("flash parsed moe blocks", flash_moe_blocks, 36);
    expect("flash expected_low 72", nc::expected_low_moe_nodes_for_graph(flash_moe_blocks), 72);
    expect("nano parsed moe blocks",
           count_moe_blocks(nc::ModelConfig{}.hybrid_layer_pattern), 28);
    const std::string dense_pattern = "M-M-M-M-**";
    const int dense_moe_blocks = count_moe_blocks(dense_pattern);
    expect("dense-only moe blocks", dense_moe_blocks, 0);
    expect("dense-only expected_low", nc::expected_low_moe_nodes_for_graph(dense_moe_blocks), 0);
    expect_str("dense-only count fails closed",
               nc::node_prio_count_ok(0, nc::expected_low_moe_nodes_for_graph(dense_moe_blocks)), false);

    expect_str("name w1 base", nc::is_base_decode_moe_kernel_name(
                    "_Z36fitq_moe_w1_a8_imma_kernel_cutlassILi1EEvPKjS2_S2_S2_S2_S2_S2_PjPfffif"), true);
    expect_str("name w2 base", nc::is_base_decode_moe_kernel_name(
                    "void nc::fitq_moe_w2_a8_imma_kernel_cutlass<1>(...)"), true);
    expect_str("name w1 ragged", nc::is_base_decode_moe_kernel_name(
                    "void nc::fitq_moe_w1_ragged_decode_kernel_cutlass<1>(...)"), true);
    expect_str("name w2 ragged", nc::is_base_decode_moe_kernel_name(
                    "void nc::fitq_moe_w2_ragged_decode_kernel_cutlass<1, true>(...)"), true);
    expect_str("name w1 prefill reject", nc::is_base_decode_moe_kernel_name(
                    "fitq_moe_w1_a8_imma_prefill_m64_1x8_ldsm_kernel_cutlass"), false);
    expect_str("name w2 prefill reject", nc::is_base_decode_moe_kernel_name(
                    "fitq_moe_w2_a8_imma_prefill_m64_kernel_cutlass"), false);
    expect_str("name unrelated", nc::is_base_decode_moe_kernel_name("fitq_a8_imma_splitk_kernel_cutlass"), false);
    expect_str("name null", nc::is_base_decode_moe_kernel_name(nullptr), false);

    expect_str("prio range 0/-5", nc::node_prio_range_supported(0, -5), true);
    expect_str("prio range -5/0", nc::node_prio_range_supported(-5, 0), true);
    expect_str("prio range equal", nc::node_prio_range_supported(0, 0), false);
    expect_str("count ok 72", nc::node_prio_count_ok(72, 72), true);
    expect_str("count mismatch", nc::node_prio_count_ok(71, 72), false);
    expect_str("count zero expected", nc::node_prio_count_ok(0, 0), false);
    expect_str("count 2/2", nc::node_prio_count_ok(2, 2), true);

    // TP spin policy.
    expect("spin default world4", nc::parse_tp_recv_spin_env(nullptr, 4), 1);
    expect("spin default world2", nc::parse_tp_recv_spin_env(nullptr, 2), 1);
    expect("spin default world1", nc::parse_tp_recv_spin_env(nullptr, 1), 0);
    expect("spin env0 world4", nc::parse_tp_recv_spin_env("0", 4), 0);
    expect("spin env1 world2", nc::parse_tp_recv_spin_env("1", 2), 1);
    expect("spin env2 world4", nc::parse_tp_recv_spin_env("2", 4), 1);
    expect("spin env0 world2", nc::parse_tp_recv_spin_env("0", 2), 0);

    // TP2 split-AR#1 max-T policy.
    expect("split_ar1 default tp2", nc::split_ar1_max_t_default(2), 32);
    expect("split_ar1 default tp4", nc::split_ar1_max_t_default(4), 16);
    expect("split_ar1 default tp1", nc::split_ar1_max_t_default(1), 16);
    expect("split_ar1 env16 tp2", nc::parse_split_ar1_max_t_env("16", 2), 16);
    expect("split_ar1 env8 tp4", nc::parse_split_ar1_max_t_env("8", 4), 8);
    expect("split_ar1 env unset tp2", nc::parse_split_ar1_max_t_env(nullptr, 2), 32);

    // GDP WY macro clamp and exact workspace math.
    expect("gdp max macro H20", nc::gdp_wy_max_macro_for_heads(20), 9);
    expect("gdp max macro H10", nc::gdp_wy_max_macro_for_heads(10), 19);
    expect("gdp max macro H24", nc::gdp_wy_max_macro_for_heads(24), 8);
    expect("gdp max macro bad", nc::gdp_wy_max_macro_for_heads(0), 0);
    expect("gdp default H20 no persist", nc::gdp_wy_default_macro_chunks(20, false, true), 4);
    expect("gdp default H20 persist off no hw", nc::gdp_wy_default_macro_chunks(20, true, false), 4);
    expect("gdp default H20 persist on", nc::gdp_wy_default_macro_chunks(20, true, true), 8);
    expect("gdp default H10 no persist", nc::gdp_wy_default_macro_chunks(10, false, true), 8);
    expect("gdp default H10 persist on", nc::gdp_wy_default_macro_chunks(10, true, true), 8);
    expect("gdp default H24 persist off", nc::gdp_wy_default_macro_chunks(24, false, true), 4);
    expect("gdp default H24 persist on", nc::gdp_wy_default_macro_chunks(24, true, true), 8);
    expect("gdp default bad heads", nc::gdp_wy_default_macro_chunks(0, false, false), 0);
    const int reqs[] = {1, 4, 6, 8, 9, 10, 16};
    const int want_h20[] = {1, 4, 6, 8, 9, 9, 9};
    for (int i = 0; i < 7; ++i) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "gdp clamp H20 req=%d", reqs[i]);
        expect(nm, nc::clamp_gdp_wy_macro_chunks(reqs[i], 20), want_h20[i]);
    }
    expect("gdp clamp H10 req16", nc::clamp_gdp_wy_macro_chunks(16, 10), 16);
    expect("gdp clamp H24 req16", nc::clamp_gdp_wy_macro_chunks(16, 24), 8);
    expect("gdp clamp req0", nc::clamp_gdp_wy_macro_chunks(0, 20), 0);
    expect("gdp clamp neg", nc::clamp_gdp_wy_macro_chunks(-1, 20), 0);

    expect("gdp bytes H20 m4", static_cast<long long>(nc::gdp_wy_active_bytes(20, 4)), 5816832LL);
    expect("gdp bytes H20 m6", static_cast<long long>(nc::gdp_wy_active_bytes(20, 6)), 8724992LL);
    expect("gdp bytes H20 m8", static_cast<long long>(nc::gdp_wy_active_bytes(20, 8)), 11633408LL);
    expect("gdp slab bytes", static_cast<long long>(nc::gdp_wy_active_bytes(24, 8)), 13959936LL);
    expect_str("gdp bytes H20 m9 <= slab",
               nc::gdp_wy_active_bytes(20, 9) <= nc::gdp_wy_active_bytes(24, 8), true);
    expect_str("gdp bytes H20 m10 clamped <= slab",
               nc::gdp_wy_active_bytes(20, nc::clamp_gdp_wy_macro_chunks(10, 20)) <=
                   nc::gdp_wy_active_bytes(24, 8), true);

    // Guard: macro_chunks == 0 makes T_MACRO_MAX == 0 and would infinite-loop the
    // t_off += T_MACRO_MAX macro loop if the old guard (0 == guard && 0 <= slab) passed.
    {
        const size_t slab = nc::gdp_wy_active_bytes(24, 8);
        auto gdp_wy_guard_ok = [](int n_heads, int macro_chunks, size_t slab_bytes) {
            if (macro_chunks <= 0) return false;
            const size_t ac = static_cast<size_t>(n_heads) * static_cast<size_t>(macro_chunks);
            const size_t sz_W = nc::fitq2_align256(ac * 48 * 128 * sizeof(float));
            const size_t sz_K = nc::fitq2_align256(ac * 128 * 48 * sizeof(float));
            const size_t sz_U = nc::fitq2_align256(ac * 64 * 48 * sizeof(float));
            const size_t sz_Q = nc::fitq2_align256(ac * 16 * 128 * sizeof(float));
            const size_t sz_M = nc::fitq2_align256(ac * 16 * 48 * sizeof(float));
            const size_t sz_g = nc::fitq2_align256(ac * sizeof(float));
            const size_t act_bytes = sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
            const size_t guard_bytes = nc::gdp_wy_active_bytes(n_heads, macro_chunks);
            return act_bytes == guard_bytes && act_bytes <= slab_bytes;
        };
        expect_str("gdp guard macro=0 rejected", gdp_wy_guard_ok(20, 0, slab), false);
        expect_str("gdp guard bad heads clamped 0 rejected",
                   gdp_wy_guard_ok(0, nc::clamp_gdp_wy_macro_chunks(4, 0), slab), false);
        expect_str("gdp guard clamped neg rejected",
                   gdp_wy_guard_ok(20, nc::clamp_gdp_wy_macro_chunks(-1, 20), slab), false);
        expect_str("gdp guard valid H20 m4 accepted", gdp_wy_guard_ok(20, 4, slab), true);
    }

    if (failed) {
        std::printf("test_fitq2_knobs: %d failure(s)\n", failed);
        return 1;
    }
    std::printf("test_fitq2_knobs: all checks passed\n");
    return 0;
}
