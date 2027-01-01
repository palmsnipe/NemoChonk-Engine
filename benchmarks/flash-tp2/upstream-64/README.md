# Flash TP2 comparison on two DGX Sparks

The experimental branch combines [copy-aware multi-lane verification](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/64), [128-row MoE prefill](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/72), [non-atomic W2 reduction](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/68), [fused A8 all-reduce fixes](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/67) and the [MTP finalize synchronization fix](https://github.com/MiaAI-Lab/NemoChonk-Engine/commit/ba675a1). It retains the fork's sharded KV reservation and direct-answer handling. The comparison measures the whole build. No single change can be credited for the observed differences.

## Setup

| CSV profile | Source | Shared KV tokens | Prefill batch | spark-attic per GPU |
|---|---|---:|---:|---:|
| stock12 | [Mia main](https://github.com/MiaAI-Lab/NemoChonk-Engine/commit/0febf4b3bb23185b4c238b392fdfdefadd328742) | 1,638,400 | 12,288 | Off |
| stock8 | Same source, separate long-context retry | 1,638,400 | 8,192 | Off |
| control | Fork tp2-v0.4.0 at `d996006` | 4,194,304 | 12,288 | 2,044 MiB |
| candidate | Experimental engine at `aa26753` | 4,194,304 | 12,288 | 2,044 MiB |

All runs used the same Flash FITQ2 3.5 bpw weights, TP=2, four slots, 1,048,576 tokens per session, and Pixtral vision on rank 1. Stock can exhaust its pool before all four sessions reach that limit. The same binary checksum was verified across ranks for each build.

Both fork runs used [the sharded launch settings](../../../KV-SHARDING.md), compact workspace, paired single-stream verification, tail handling, wide DSA and two parallel selector CTAs per head. The adaptive prefill experiment stayed off. For the candidate, the following environment was added to the guarded launcher.

```bash
export NC_FITQ2_MOE_M128=1 NC_FITQ2_MOE_W2_NOATOMIC=1
export NC_FLASH_V7_FUSED_MULTI=1 NC_TP2_DISPATCH_LOG=1
```

W2 is opt-in. M128 defaults to eligible batches of at least 4,096 rows. The optional log showed W2 and M128 dispatch on both ranks and the head scheduling two GPU lanes alongside two copy lanes with a maximum copy proposal of six. Normal GPU draft depth remains capped at four.

## Results

For a workload dominated by four coding sessions, keep v0.4.0 as the reference. The candidate improved one- and two-stream coding by 5.7% and 4.5%, respectively. Four-stream coding fell 5.9% and cached 128K decode fell 7.9%. Cold prefill improved by 1.5% at four 16K prompts and 2.0% at four 128K prompts, leaving a 2.4% gap to stock at 128K.

| Workload | Mia | v0.4.0 | Candidate |
|---|---:|---:|---:|
| Coding ×1, tok/s | 45.26 | 56.43 | 59.65 |
| Coding ×2, tok/s | 67.15 | 83.83 | 87.64 |
| Coding ×4, tok/s | 93.77 | 121.81 | 114.65 |
| Coding ×4, median TTFT (s) | 0.619 | 0.302 | 0.311 |
| Reasoning ×1, tok/s | 46.05 | 48.19 | 48.36 |
| Reasoning ×2, tok/s | 71.80 | 70.20 | 72.83 |
| Reasoning ×4, tok/s | 104.97 | 105.45 | 104.05 |
| Mixed copy and coding ×4, tok/s | 91.14 | 109.91 | 109.08 |
| Cold 4K ×4, input tok/s | 2,503 | 2,478 | 2,481 |
| Cold 16K ×4, input tok/s | 2,803 | 2,663 | 2,703 |
| Cold 16K ×4, median TTFT (s) | 23.229 | 24.053 | 23.692 |
| Cold 128K ×4, input tok/s | 2,821 | 2,699 | 2,754 |
| Cold 128K ×4, median TTFT (s) | 186.183 | 194.359 | 190.471 |
| Changed suffix 128K ×4, greedy tok/s | 87.83 | 100.15 | 91.04 |
| Cached 128K ×4, sampled tok/s | 95.39* | 110.36 | 101.60 |
| Cached 128K ×4, median TTFT (s) | 0.152* | 0.145 | 0.155 |

\* These two measurements use stock8. Its cold 128K prefill was 2,749 tok/s with median TTFT of 191.102 s. All other stock numbers use stock12.

The candidate trailed the control in all three four-way short coding batches (117.36, 109.41, 117.56 versus 118.57, 121.17, 125.92 tok/s). On mixed workloads, the candidate accepted 606 copy tokens versus 551 on the control, with similar total throughput. The changed suffix reused 525,701 of 525,881 input tokens on the candidate. Each subsequent replay reused all 525,881. The slower cached generation therefore occurred even with a full prefix hit.

## Safety and test scope

All launches required at least 117 GiB available per node, the 5 GiB engine reserve, and independent watchdogs at 5 GiB sustained for four seconds and 2 GiB emergency. The worker watchdog ended two stock runs. The 16,384-token default batch stopped during the first 16K test. With 12,288, stock completed all short tests, cold 128K and the first greedy follow-up, then stopped during sampled cached generation. Only the 8,192 retry completed all the long tests on stock. Partial batches are excluded. No watchdog threshold changed.

The candidate logs a new advisory from #64. The static 90% estimate with a 6 GiB allowance counts the entire logical KV allocation, including the 2,044 MiB mapped from spark-attic per rank. It estimated an excess of 541 MiB on rank 0 and 801 MiB on rank 1. The external watchdogs use actual available memory. Sampled minima through the concurrent chat check were 5.21 and 5.77 GiB on the candidate, versus 5.33 and 5.89 GiB on the control. During the subsequent isolated restore tests, the head watchdog recorded 5,081 MiB for a dip lasting 758 ms before recovery. Neither fork run tripped the watchdog. The head has little extra margin for other processes.

## Correctness

* The experimental branch passed the host tests, 80 Python tests and 216 GPU checks on each Spark. M128 matched the M64 reference bit for bit. The new W2 reduction repeated bitwise across ten runs with maximum absolute error 1.91e-6 against its reference. The A8 all-reduce kernel test reported zero differing bits.
* Both ranks passed full-pool write, readback, copy, table, release and spark-attic boundary checks. All builds returned the same four short greedy answers and passed arithmetic, image OCR and structured tool-call checks. On the fork the health endpoint reports local rank-0 vision only, so it says false even though the rank-1 encoder loaded and read BIRCH correctly. Upstream [#48](https://github.com/MiaAI-Lab/NemoChonk-Engine/issues/48) addresses this reporting discrepancy.
* Each build passed 46/46 cold retrievals, 6/6 exact-copy checks and all 12 replies in four three-turn chats. Stock used its 8K retry for the chat test. The candidate reused 4,198 and 4,210 prompt tokens per chat on turns two and three.
* The candidate also passed 20 JSON and streaming direct-answer format checks with reasoning disabled, the MTP restore test and direct prefix tests across page boundaries and concurrent turns. These checks cover selected behavior and numeric kernels. They do not establish identical sampled outputs or general model quality.

## Reproduction

[Batch results](batches.csv) and [individual request records](requests.csv) exclude warm-ups. Hashes cover sorted JSON bodies before adding the common model ID. The stock and fork templates can render different token counts from identical requests. The comparison used separate server starts, stock first, then control, then candidate. Within each short run we rotated the concurrency order and reversed task order on the second pass.

* Decode pools output tokens minus one per stream over the sum of batch decode windows, from earliest nonempty event to last response close. These rates are aggregate. Generated Python was neither executed nor graded.
* Coding used temperature 0.7, reasoning off and 400 output tokens. The reasoning workload used temperature 1 and a 400-token cap. Its rate measures reasoning generation only. Mixed batches paired two literal copies with two sampled coding requests, with a 230-token cap per stream.
* Effective prefill divides total uncached input by the summed time until the last first token in each batch. TTFT is the median of batch medians, counting the first text or reasoning delta. Retrieval used greedy six-digit responses. Each 128K cold run was a single batch of four, followed by a changed suffix and three identical sampled replays of that longer request.
* Three trials per short workload give directional evidence. Sampling, draft acceptance and the last stream to finish can change the ranking. All measured batches matched the server generation counter. A full-pool memory test is separate from model inference at four million tokens.

From the repository root, check the saved fixtures offline. For live trials use a fresh, isolated, guarded server with no other traffic. The runner sends synthetic requests and can evict existing cache entries. The long run is memory intensive. Use the 8,192 batch for the stock long test on this hardware.

```bash
python3 benchmarks/flash-tp2/compare_tp2.py --verify
python3 benchmarks/flash-tp2/compare_tp2.py --base "$BASE_URL" --section short
python3 benchmarks/flash-tp2/compare_tp2.py --base "$BASE_URL" --section long
```

Use `--section all` for both phases in a single process. Set `BASE_URL` to the HTTP root without `/v1`. The original measurements used a local driver. The checked-in replay reconstructs the same requests and uses the existing streaming client.
