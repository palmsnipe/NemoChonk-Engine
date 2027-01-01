# Experimental Flash FITQ2 TP2 KV sharding

This fork targets two headless GB10 Sparks connected by the existing RDMA transport. It uses the same FITQ2 weights and FP8 KV and index formats. The ordinary unsharded path remains the default.

Each sequence still uses one shared page table with 256 tokens per logical page. The even-numbered sparse attention layers live on rank 0 and the odd ones on rank 1. Rank 0 also owns the draft layer. Vision stays on rank 1. Both ranks project queries and outputs as before. The owner runs attention for each half and transfers the peer query and result over RDMA. This adds two synchronization points per attention layer. The default sharded path skips replicated-cache sequence-parallel prefill and row-parallel draft caching. The opt-in mirror path below changes prefill only.

| Shared tokens | Pages | Maximum prefill batch | Per-session ceiling |
|---:|---:|---:|---:|
| 3,145,728 | 12,288 | 16,384 | 1,048,576 |
| 4,194,304 | 16,384 | 8,192 | 1,048,576 |
| 4,194,304 | 16,384 | 12,288 with compact scratch only | 1,048,576 |

Four sessions share the pool dynamically. The 3M profile cannot hold four unrelated full-length sessions. Leave room for output, speculation and checkpoint pages even at 4M.

## Requirements

* Build with `make TARGET=spark all build/test_tp2_pool` with inference stopped. Keep the rank binaries in a separate directory from the stable build.
* Both hosts need spark-attic 0.1.9 with 2,044 MiB available and a working local socket and key. Docker mounts the runtime directory and key read-only. The head bootstrap requests a lease and drops privileges before running the engine. The engine maps the loan to the beginning of each local KV buffer and checks both boundaries and the transition to regular GPU memory. Allocation failures stop startup.
* Keep the external memory watchdog running on both ranks, including the 5 GiB sustained and 2 GiB emergency thresholds. The lab used a separate watchdog on each host. Neither the watchdog nor its site-specific wrapper is bundled here. The launcher does not start those processes.
* The measured deployment sets `NC_TP2_SHARD=1`, `MAX_SLOTS=4`, `MAX_SEQ_LEN=1048576`, `NC_FITQ2_TP2_VISION_RANK1=1`, `MEM_CHECK=1`, `MEM_NEED_GIB=117`, `NC_SPARK_MEM_RESERVE_GIB=5` and the matching `NC_KV_POOL_PAGES` and `MAX_BATCH` values above.

For an already configured FITQ2 TP2 checkout, these environment variables select 4M. Review them with a dry run before using your guarded startup workflow. Keep separate worker binaries for the experimental checkout. Never launch over an active service.

```bash
export NC_TP2_SHARD=1 NC_KV_POOL_PAGES=16384 MAX_BATCH=8192
export MAX_SLOTS=4 MAX_SEQ_LEN=1048576 NC_FITQ2_TP2_VISION_RANK1=1
export MEM_CHECK=1 MEM_NEED_GIB=117 NC_SPARK_MEM_RESERVE_GIB=5
export WORKER_BIN_SUBDIR=.cache/nemochonk-sharded/worker-bin
# Profile B from the two-Spark benchmarks
export NC_SHARD_ATTN=1 NC_SHARD_PACK=1 NC_SHARD_SPEC=0
DRY_RUN=1 ./start-flash-fitq-tp2.sh
```

For 3M, change both `NC_KV_POOL_PAGES=12288` and `MAX_BATCH=16384`. Use a separate shell for the standard unsharded launcher.

## Flash TP2 v0.5.0

The [v0.5.0 benchmark profile](benchmarks/flash-tp2/mia-d791b4d/#profiles-and-checks) uses the 4M settings above plus compact scratch, a 12,288-token prefill batch and the performance switches listed in that report. Set them in the same shell before the dry run. Keep the external watchdogs active on both hosts. For an upgrade, stop inference before rebuilding, deploy the same binary on both ranks and update the HTTP server. The 3.5 bpw weights are unchanged.

Leave `NC_SPARK_ATTIC` unset for sharded KV. With `NC_TP2_SHARD=1`, both ranks already borrow 2,044 MiB each from spark-attic for KV. The upstream flag requests a second allocation for saved prompt states and the launcher rejects that combination. The sharded profile retains 16 prompt states in ordinary memory. Check the logs on both ranks for the display KV mapping and 16,384 physical pages.

## Experimental prefill options

Apply these switches to the guarded 4M configuration above. All three are off by default.

* `NC_SHARD_MIRROR=1` lets each GPU attend to its own queries during eligible large prefills. The owner gathers complete prefix pages, including index scales, into existing scratch space. Its peer receives a temporary contiguous view for one layer. Only the owner commits new KV. Small batches, unaligned prefixes, too much history and oversized prefixes use the owner path.
* `NC_SHARD_MIRROR_SP=1` also splits sparse index scoring across both GPUs when the prefix is mirrored and the sequence-parallel indexer is eligible. It needs the first switch.
* `NC_SHARD_COMPACT=1` reuses the grouped expert output region for peer and score scratch. The first 32 rows of expert output remain separate for overlapped decode and verification. This switch requires compatible FITQ2 scratch aliases for `MAX_BATCH=12288`. The launcher and engine reject a 16,384-row batch with the 4M pool.

Two independent opt-in switches address stream timing on the 12K profile. Both default to zero.

* `NC_SHARD_TAIL=1` gives comparable long text prompts a short final round. The scheduler handles up to one page per request in that round. The starts cluster closer together, at the cost of later first content on the earliest stream. This leaves the mixed-decode, vision and single-request paths alone.
* `NC_SHARD_PAIR_SINGLE=1` uses the paired attention kernel when a short verification or drafting graph has just one lane. Keep `NC_SHARD_SPEC=0` to retain the original multi-lane and checkpoint behavior. Both ranks choose the same path from the graph shape.

To reproduce the v0.3.0 or v0.4.0 profiles on a configured cluster, first apply the guarded 4M exports above. Add these variables in the same shell before the dry run. Keep both watchdogs active for the actual start.

```bash
# C: maximize measured cold prefill throughput
export NC_SHARD_MIRROR=1 NC_SHARD_MIRROR_SP=1 NC_SHARD_COMPACT=1 MAX_BATCH=12288
export NC_SHARD_TAIL=0 NC_SHARD_PAIR_SINGLE=0
# E2: include the next line for closer stream starts and single-lane pairing
export NC_SHARD_TAIL=1 NC_SHARD_PAIR_SINGLE=1
unset NC_STOCH_COPY_CONC_MIN_LEN NC_V7_MULTI_RHO_SCALE
DRY_RUN=1 ./start-flash-fitq-tp2.sh
```

For the [v0.4.0 two-Spark measurements](benchmarks/flash-tp2/pr60/direct/), use E2 with the defaults `NC_DECODE_DSA_WIDE=1` and `NC_DECODE_DSA_H8_CTAS_MULT=2`. The latter accepts values from 1 to 4. Set `NC_DECODE_DSA_WIDE=0` before launch for a scalar scoring control. This does not revert the separate rank selector or direct-answer changes. Rebuild with inference stopped and deploy the matching binary on both ranks. Update the HTTP server too.

See the [timing and decode comparison](benchmarks/flash-tp2/v0.3.0/followup/) and [scheduler retest](benchmarks/flash-tp2/v0.3.0/concurrent/).

Changing the prefill batch affects transient memory and scheduling. Keep all checks and both external watchdogs in place. See the [two-Spark comparison](benchmarks/flash-tp2/v0.3.0/) before selecting a profile.

## Validation

With the engine stopped, the offline CUDA test `build/test_tp2_pool PAGES RANK` requires the same attic mounts and access as the engine. It writes every local KV and index word, copies the last page to the first, checks readback, verifies four slot tables and tests page reuse. This exercises capacity independently of generation quality. Verify actual image recognition through the API when vision is offloaded to rank 1.

For live coverage, use an idle cluster and run `python3 tests/test_flash_sharded_api.py http://HEAD:8888 PAGES` with 12288 or 16384 as the page count. The test creates four independent synthetic inventories with different priority codes at different positions. The two ranks must advance the expert-transfer RDMA sequence before starting a sharded attention exchange. Without that dependency an early prototype stalled during greedy decoding even though the HTTP health check remained responsive.

## Paired measurements on two GB10 Sparks

Each row uses one streamed batch per workload. The coding batch uses temperature 0.7 and 400 generated tokens per request. Aggregate decode excludes the first token of each response. The cold retrieval batch uses about 16K tokens per request and greedy sampling. Effective prefill divides all uncached input tokens by elapsed time until the last stream starts. TTFT is the median per-request time to first nonempty token.

The first two sharded profiles precede the scheduler fix. The final 4M profile includes it. [Measurements and workload details](benchmarks/flash-tp2/) include hashes of the matched inputs.

| Profile | Requests | Coding decode (tok/s) | Cold 16K prefill (tok/s) | Cold 16K TTFT (s) |
|---|---:|---:|---:|---:|
| Upstream | 1 | 47.72 | 2,925 | 5.60 |
| 3M | 1 | 43.17 | 2,631 | 6.23 |
| 4M before fix | 1 | 46.03 | 2,540 | 6.45 |
| 4M final | 1 | 45.39 | 2,524 | 6.49 |
| Upstream | 2 | 73.33 | 2,893 | 8.48 |
| 3M | 2 | 66.08 | 2,616 | 12.47 |
| 4M before fix | 2 | 68.95 | 2,524 | 11.30 |
| 4M final | 2 | 65.29 | 2,463 | 11.48 |
| Upstream | 4 | 100.88 | 2,904 | 19.63 |
| 3M | 4 | 98.18 | 2,614 | 21.83 |
| 4M before fix | 4 | 96.99 | 2,478 | 21.68 |
| 4M final | 4 | 97.38 | 2,463 | 21.66 |

The request hashes and generation counters matched across configurations. Four fixed greedy replies matched byte for byte. All measured profiles returned all 18 expected values across the 4K, 16K and changed-suffix batches. The changed suffixes produced no reuse on the baseline. The capacity test writes the entire pool offline. Live runs do not establish accuracy at four simultaneous million-token contexts.

## Checks and limitations

The full-pool, isolation, long retrieval and minimum memory observations below come from the sharding tests before the prefix change. The final build repeated the matched throughput and retrieval workloads, OCR and direct chat checks.

* All 210 kernel checks passed. Both ranks passed full-buffer CUDA readback and page table tests at both capacities. The live service allocated 7 sparse layers on rank 0 and 6 on rank 1. Both reported 2,044 MiB borrowed from spark-attic.
* Four concurrent 24,254-token inventories returned four distinct expected answers in 37.72 seconds at 3M and 38.68 seconds at 4M. Image OCR and structured tool calls succeeded on each. The head health flag for local vision was false because vision ran on the worker.
* At 4M, an additional 110,967-token retrieval was correct both cold and on exact replay. TTFT fell from 45.679 seconds to 0.043 seconds with all prompt tokens cached.
* The minimum sampled Linux MemAvailable during startup and paired benchmarks was 9.89/9.77 GiB at 3M and 6.57/7.42 GiB at 4M on ranks 0/1. The extended 4M checks saw rank 1 reach 7.40 GiB. Memory was sampled approximately every half second. These are observations, not guarantees for every workload.

## Direct-answer continuation fix

The direct-answer measurements below compare sharded 4M before and after the fix. The original Flash scheduler at 8300e53 accepted the HTTP tokenizer's two-token suffix hint but never used it. This branch adapts the upstream 0e1f7ed implementation to Flash. For text-only direct answers, both ranks save the recurrent state immediately before the temporary thinking markers. The temporary suffix (originally two tokens, now three with a newline on Flash TP2) gets the next prefill turn so the first response does not wait behind unrelated cold prompts. The exact prompt snapshot remains available. This optimization leaves image requests and the HTTP opt-out (`NC_DIRECT_PREFIX_CACHE=0`) unchanged.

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

## Experimental throughput switches

Pass these environment variables to the TP2 launcher on the head. It sends the same values to both ranks. All three default to 0. Use the same binary on both Sparks. The worker reads the head's graph eligibility decision from the trunk command, so mixing builds can stall short packed requests.

| Switch | Effect with sharded KV |
|---|---|
| `NC_SHARD_ATTN=1` | The layer owner computes the sparse index. For eligible batches of at least 64 rows, transfer the 4,096 query values per row while processing local attention. The receiver uses the expired index normalization buffer, then waits for the transfer before processing the peer queries. |
| `NC_SHARD_PACK=1` | Batch eligible short text prompts up to the reusable checkpoint, publish each lane's state, then batch the two transient assistant markers. Only the last pass samples. The existing page, row and causal work limits still apply. Longer prompts, vision and forced splits retain the existing paths. |
| `NC_SHARD_SPEC=1` | Combine the two 16-head groups in one CUDA launch for short verification and draft graphs. Preserve the long-context split-K path. Run eligible text-only draft cache updates locally on the owner and keep distributed projections and image broadcasts synchronized. |

All three switches leave the draft depth policy, sampling parameters, page capacity, vision placement and memory guards unchanged. [Benchmark details and replay](benchmarks/flash-tp2/README.md#sharded-optimization-trials) cover the 4M configuration.
