#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace nc {

// ---------------------------------------------------------------------------
// Split-K decode dispatch selector.
// Mirrors the host-side behavior of choose_decode_n128_split_k in
// src/kernels/fitq_kernels.cu (n_blk = N/128, n_kb = K/128).
// ---------------------------------------------------------------------------
inline int choose_decode_n128_split_k(int N, int K, int M) {
    const int n_blk = N >> 7;
    const int n_kb  = K >> 7;
    if (n_blk <= 0 || n_blk > 512 || n_kb < 4) return 1;
    int target_sk = 1;
    if (M <= 8) {
        if (n_blk <= 8)        target_sk = 4; // small-N decode
        else if (n_blk <= 16)  target_sk = 2;
        else if (n_blk >= 64 && n_blk <= 96) target_sk = 2; // generic 64..96 N-blocks
        else                   target_sk = 1;
    } else {
        if (n_blk <= 8)        target_sk = 6;
        else if (n_blk <= 16)  target_sk = 4;
        else if (n_blk <= 32)  target_sk = 3;
        else if (n_blk <= 48)  target_sk = 2;
        else                   target_sk = 1;
    }
    const int max_sk = std::max(1, n_kb / 2);
    return std::min(target_sk, max_sk);
}

// SM-count-aware split-K decode dispatch selector.
// Preserves the 48-SM Spark table when sm_count < 128; on high-SM discrete GPUs
// (e.g., 188-SM RTX PRO 6000 SM120), scales split-K so dense GEMVs saturate the SMs
// while clamping strictly to the 21.9 MiB sk_partial buffer (44928 / (n_blk * M)).
inline int choose_decode_n128_split_k_sm(int N, int K, int M, int sm_count) {
    if (sm_count < 128) return choose_decode_n128_split_k(N, K, M);
    const int n_blk = N >> 7;
    const int n_kb  = K >> 7;
    if (n_blk <= 0 || n_blk > 512 || n_kb < 4) return 1;
    int target_sk = 1;
    if (n_blk <= 8)        target_sk = 8;
    else if (n_blk <= 16)  target_sk = 6;
    else if (n_blk <= 32)  target_sk = 4;
    else if (n_blk <= 48)  target_sk = 4; // 44*4 = 176 CTAs on 188 SMs (~94% occupancy!)
    else if (n_blk <= 96)  target_sk = 2;
    else                   target_sk = 1;
    const int max_sk_k   = std::max(1, n_kb / 2);
    const int m_safe     = std::max(1, M);
    const int max_sk_buf = std::max(1, 44928 / std::max(1, n_blk * m_safe));
    return std::min(target_sk, std::min(max_sk_k, max_sk_buf));
}

// ---------------------------------------------------------------------------
// TP2/TP4 CUDA-graph MoE node-priority policy.
// Both World 2 (Round 29 verified) and World 4 default-on (env
// `NC_FITQ2_GRAPH_NODE_PRIO=0` disables it).
// `NC_STREAM_PRIO=0` only affects stream priority creation; it is intentionally
// independent of graph node priority.
// ---------------------------------------------------------------------------
inline bool default_graph_node_prio(int tp_world) {
    return tp_world == 2 || tp_world == 4;
}

inline int graph_node_prio_max_t_default(int tp_world) {
    return (tp_world == 2) ? 32 : 16;
}

inline bool parse_graph_node_prio_env(const char* env, int tp_world) {
    if (env) return std::atoi(env) != 0;
    return default_graph_node_prio(tp_world);
}

inline bool graph_node_prio_gate(int tp_world, bool is_fitq2, int total_rows,
                                 bool env_enabled, int min_t = 9, int max_t = 16) {
    if (!is_fitq2 || !env_enabled) return false;
    if (tp_world != 2 && tp_world != 4) return false;
    if (min_t > max_t) return false;
    return total_rows >= min_t && total_rows <= max_t;
}

inline int expected_low_moe_nodes_for_graph(int n_moe_layers) {
    return (n_moe_layers > 0) ? (2 * n_moe_layers) : 0;
}

// Base decode MoE W1/W2 kernels captured by the T=9..16 FITQ2 trunk graph.
// Deliberately does not match prefill/variant names that merely share a prefix.
inline bool is_base_decode_moe_kernel_name(const char* name) {
    if (!name) return false;
    return std::strstr(name, "fitq_moe_w1_a8_imma_kernel_cutlass") != nullptr ||
           std::strstr(name, "fitq_moe_w2_a8_imma_kernel_cutlass") != nullptr ||
           std::strstr(name, "fitq_moe_w1_ragged_decode_kernel_cutlass") != nullptr ||
           std::strstr(name, "fitq_moe_w2_ragged_decode_kernel_cutlass") != nullptr;
}

inline bool node_prio_range_supported(int least_prio, int greatest_prio) {
    return least_prio != greatest_prio;
}

inline bool node_prio_count_ok(int n_low, int expected_low) {
    return expected_low > 0 && n_low == expected_low;
}

// ---------------------------------------------------------------------------
// TP receive spin policy. `NC_TP_SPIN` defaults to 1 for both TP2 (Round 35
// Gate 0A: -0.6..-2.0 ms/step across C=1..4 & greedy) and TP4 (world 4).
// The 200 ms idle fallback in src/tp_comm.cpp read_exact() preserves 0% idle CPU.
// ---------------------------------------------------------------------------
inline int parse_tp_recv_spin_env(const char* env, int tp_world) {
    if (env) return std::atoi(env) != 0 ? 1 : 0;
    return (tp_world == 2 || tp_world == 4) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// TP2 split-AR#1 max-T policy. Default is 32 for TP2 (Round 29: FP32 decode MoE
// extended to T<=32) and 16 for TP4/world4.
// ---------------------------------------------------------------------------
inline int split_ar1_max_t_default(int tp_world) {
    return (tp_world == 2) ? 32 : 16;
}

inline int parse_split_ar1_max_t_env(const char* env, int tp_world) {
    return env ? std::atoi(env) : split_ar1_max_t_default(tp_world);
}

// ---------------------------------------------------------------------------
// GDP WY macro/workspace guards (H=20 / TP2, H=10 / TP4).
// NC_GDP_WY_MACRO is already env-supported; defaults are intentionally not
// changed here. Every macro override must pass explicit NC_GDP_WY_PERSIST=0 and
// NC_GDP_WY_MACRO=<4|6|8> because default MX8/QMMA can flip persistent-L2 on
// (and its default macro to 8). Never use NC_GDP_WY_PERSIST=1 as a fix.
// ---------------------------------------------------------------------------
inline constexpr int GDP_WY_MAX_TOTAL_CHUNKS = 24 * 8; // 192
inline constexpr int GDP_WY_SLAB_HEADS       = 24;
inline constexpr int GDP_WY_SLAB_MACRO       = 8;
inline constexpr int GDP_WY_MAX_CHUNKS_MACRO = 8;

inline int gdp_wy_max_macro_for_heads(int n_heads) {
    return (n_heads > 0) ? (GDP_WY_MAX_TOTAL_CHUNKS / n_heads) : 0;
}

inline int clamp_gdp_wy_macro_chunks(int requested, int n_heads) {
    const int max_m = gdp_wy_max_macro_for_heads(n_heads);
    if (requested <= 0 || max_m <= 0) return 0;
    return std::min(requested, max_m);
}

inline int gdp_wy_default_macro_chunks(int n_heads, bool use_persist_l2, bool has_persist) {
    if (use_persist_l2 && has_persist) return GDP_WY_MAX_CHUNKS_MACRO;
    const int max_m = gdp_wy_max_macro_for_heads(n_heads);
    if (n_heads <= 0 || max_m <= 0) return 0;
    return (n_heads <= 12) ? std::min(GDP_WY_MAX_CHUNKS_MACRO, max_m) : 4;
}

inline std::size_t fitq2_align256(std::size_t x) {
    return (x + 255ULL) & ~255ULL;
}

inline std::size_t gdp_wy_active_bytes(int n_heads, int macro_chunks) {
    if (n_heads <= 0 || macro_chunks <= 0) return 0;
    const std::size_t ac = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(macro_chunks);
    const std::size_t sz_W = fitq2_align256(ac * 48 * 128 * sizeof(float));
    const std::size_t sz_K = fitq2_align256(ac * 128 * 48 * sizeof(float));
    const std::size_t sz_U = fitq2_align256(ac * 64 * 48 * sizeof(float));
    const std::size_t sz_Q = fitq2_align256(ac * 16 * 128 * sizeof(float));
    const std::size_t sz_M = fitq2_align256(ac * 16 * 48 * sizeof(float));
    const std::size_t sz_g = fitq2_align256(ac * sizeof(float));
    return sz_W + sz_K + sz_U + sz_Q + sz_M + sz_g;
}

} // namespace nc
