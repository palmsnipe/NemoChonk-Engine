# Experimental Flash FITQ2 TP2 KV sharding

This branch targets two headless GB10 Sparks connected by the existing RDMA transport. It uses the same FITQ2 weights and FP8 KV and index formats. The ordinary unsharded path remains the default.

Each sequence still uses one shared page table with 256 tokens per logical page. The even-numbered sparse attention layers live on rank 0 and the odd ones on rank 1. Rank 0 also owns the draft layer. Vision stays on rank 1. Both ranks project queries and outputs as before. The owner runs attention for each half and transfers the peer query and result over RDMA. This adds two synchronization points per attention layer. Sharded execution skips the replicated-cache sequence-parallel prefill and row-parallel draft cache paths.

| Shared tokens | Pages | Maximum prefill batch | Per-session ceiling |
|---:|---:|---:|---:|
| 3,145,728 | 12,288 | 16,384 | 1,048,576 |
| 4,194,304 | 16,384 | 8,192 | 1,048,576 |

Four sessions share the pool dynamically. The 3M profile cannot hold four unrelated full-length sessions. Leave room for output, speculation and checkpoint pages even at 4M.

## Requirements

* Build with `make TARGET=spark all build/test_tp2_pool` with inference stopped. Keep the rank binaries in a separate directory from the stable build.
* Both hosts need spark-attic 0.1.9 with 2,044 MiB available and a working local socket and key. Docker mounts the runtime directory and key read-only. The head bootstrap requests a lease and drops privileges before running the engine. The engine maps the loan to the beginning of each local KV buffer and checks both boundaries and the transition to regular GPU memory. Allocation failures stop startup.
* Keep the external memory watchdog running on both ranks, including the 5 GiB sustained and 2 GiB emergency thresholds. Use the guarded cluster launcher. The upstream start script alone does not start these local watchdogs.
* The launcher sets `NC_TP2_SHARD=1`, `MAX_SLOTS=4`, `MAX_SEQ_LEN=1048576`, `NC_FITQ2_TP2_VISION_RANK1=1`, `MEM_CHECK=1`, `MEM_NEED_GIB=117`, `NC_SPARK_MEM_RESERVE_GIB=5` and the matching `NC_KV_POOL_PAGES` and `MAX_BATCH` values above.

## Validation

With the engine stopped, the offline CUDA test `build/test_tp2_pool PAGES RANK` requires the same attic mounts and access as the engine. It writes every local KV and index word, copies the last page to the first, checks readback, verifies four slot tables and tests page reuse. This exercises capacity independently of generation quality. Verify actual image recognition through the API when vision is offloaded to rank 1.

For live coverage, use an idle cluster and run `python3 tests/test_flash_sharded_api.py http://HEAD:8888 PAGES` with 12288 or 16384 as the page count. The test creates four independent synthetic inventories with different priority codes at different positions. The two ranks must advance the expert-transfer RDMA sequence before starting a sharded attention exchange. Without that dependency an early prototype stalled during greedy decoding even though the HTTP health check remained responsive.

## Paired measurements on two GB10 Sparks

Each row uses one streamed batch per workload. The coding batch uses temperature 0.7 and 400 generated tokens per request. Aggregate decode excludes the first token of each response. The cold retrieval batch uses about 16K tokens per request and greedy sampling. Effective prefill divides all uncached input tokens by elapsed time until the last stream starts. TTFT is the median per-request time to first nonempty token.

| Shared tokens | Requests | Coding decode (tok/s) | Cold 16K prefill (tok/s) | Cold 16K TTFT (s) |
|---:|---:|---:|---:|---:|
| 1,638,400 | 1 | 47.72 | 2925 | 5.60 |
| 1,638,400 | 2 | 73.33 | 2893 | 8.48 |
| 1,638,400 | 4 | 100.88 | 2904 | 19.63 |
| 3,145,728 | 1 | 43.17 | 2631 | 6.23 |
| 3,145,728 | 2 | 66.08 | 2616 | 12.47 |
| 3,145,728 | 4 | 98.18 | 2614 | 21.83 |
| 4,194,304 | 1 | 46.03 | 2540 | 6.45 |
| 4,194,304 | 2 | 68.95 | 2524 | 11.30 |
| 4,194,304 | 4 | 96.99 | 2478 | 21.68 |

The request hashes and generation counters matched across configurations. Four fixed greedy replies matched byte for byte. Both experimental profiles returned all 18 expected values across the 4K, 16K and changed-suffix batches. The changed suffixes produced no reuse on the baseline. The capacity test writes the entire pool offline. Live runs do not establish accuracy at four simultaneous million-token contexts.
## Checks and limitations

* All 210 kernel checks passed. Both ranks passed full-buffer CUDA readback and page table tests at both capacities. The live service allocated 7 sparse layers on rank 0 and 6 on rank 1. Both reported 2,044 MiB borrowed from spark-attic.
* Four concurrent 24,254-token inventories returned four distinct expected answers in 37.72 seconds at 3M and 38.68 seconds at 4M. Image OCR and structured tool calls succeeded on each. The head health flag for local vision was false because vision ran on the worker.
* At 4M, an additional 110,967-token retrieval was correct both cold and on exact replay. TTFT fell from 45.679 seconds to 0.043 seconds with all prompt tokens cached.
* The minimum sampled Linux MemAvailable during startup and paired benchmarks was 9.89/9.77 GiB at 3M and 6.57/7.42 GiB at 4M on ranks 0/1. The extended 4M checks saw rank 1 reach 7.40 GiB. Memory was sampled approximately every half second. These are observations, not guarantees for every workload.

## Direct-answer continuation fix

The original Flash scheduler at 8300e53 accepted the HTTP tokenizer's two-token suffix hint but never used it. This branch adapts the upstream 0e1f7ed implementation to Flash. For text-only direct answers, both ranks save the recurrent state immediately before the temporary thinking markers. The final two tokens get the next prefill turn so the first response does not wait behind unrelated cold prompts. The exact prompt snapshot remains available. This optimization leaves image requests and the HTTP opt-out (`NC_DIRECT_PREFIX_CACHE=0`) unchanged.

On a dedicated idle server run these checks with the actual socket and base URL.

```sh
python3 tests/direct_cache_test.py --socket "$TEST_SOCKET" --expect-mtp
python3 tests/flash_direct_chat.py "$BASE_URL" --tag "$(date +%s)"
python3 tests/flash_direct_chat.py "$BASE_URL" --count 1 --rows 1050 --tag "$(date +%s)"
```

The native regression accepts early termination only on the engine's EOS token (2). A first-token EOS ends the request before speculation. The test still checks token accounting, all prefix lengths, and actual speculative drafting for multi-token continuations. The streaming check reads cache counts from the response and checks each conversation's answer.

| Four concurrent streams | Median TTFT before | Median TTFT after | Cached tokens per request after |
|---|---:|---:|---:|
| Cold prompt | 4.41 s | 4.62 s | 0 / 4,201 |
| First follow-up | 7.26 s | 0.38 s | 4,199 / 4,213 |
| Second follow-up | 0.65 s | 0.38 s | 4,211 / 4,225 |

One matched batch of four independent synthetic chats, with greedy decoding and identical messages on each build. TTFT measures time to first nonempty streamed content. The first follow-up originally reused zero tokens. The second previously matched a page-aligned 4,096 tokens. On a separate single chat the first follow-up reused 13,738 of 13,752 tokens and took 0.132 s to first content. Cache entries remain subject to eviction and restarts.

The fresh-ID repeat measured 4.53 s, 0.38 s and 0.41 s respectively. All 14 native lengths passed with MTP activity. A separate one-token check across the same page boundaries had 14 correct exact hits, 14 correct continuations and zero false hits on changed history. Anthropic Messages also passed a follow-up, exact retry and edit control. Vision OCR and tool calling passed. These live continuation tests used text prompts up to 13,764 tokens and did not attempt a full 4M live fill.
