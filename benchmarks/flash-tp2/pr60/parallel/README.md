# Parallel radix selection after PR #60

This experiment tests whether the 4K sampled slowdown in [the first study](../) was reproducible. The original comparison was a single pair of 220-token replies. Even a fixed seed produced different continuations. Timing the GPU work separately from the model's speculative acceptance helps explain the variation.

## What changed

The experimental engine at `a1317b7` retains [rolliejg's eight-head scorer](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/60). It parallelizes the exact threshold search that follows scoring. Previously one thread scanned up to 2,048 bins, then up to 256 bins in each of three refinement passes. Now 256 threads sum disjoint ranges and compute how many entries occur above each range. Only the lane containing the requested rank chooses the bin. This also handles the overflow path for concentrated scores. The same selector serves both four- and eight-head decode. No new runtime knobs, model weights or global scratch allocations are required.

### Short cached replies

| 4K test | Stable v0.3.0 | PR #60 | Parallel selection |
|---|---:|---:|---:|
| Same sampled prompt, 12 replies (tok/s) | 42.83 | 55.53 | 54.31 |
| Sampled time per speculative cycle (ms) | 51.11 | 56.48 | 55.06 |
| Sampled cycles per reply | 100.3 | 70.0 | 73.4 |
| Greedy control, 4 replies (tok/s) | 41.18 | 52.67 | 51.60 |
| Eight different sampled tasks (tok/s) | 46.95 | — | 46.25 |
| Equal-length subset, 7 tasks (tok/s) | 46.89 | — | 45.67 |

Wall throughput is total completion tokens divided by total request time, including cached prompt handling. The original 56.6 vs 52.6 tok/s pair didn't predict the repeated result. On the repeated prompt, the new selector reduced time per speculative cycle by 2.5% versus PR #60, but averaged 3.4 more cycles per reply. The eight different tasks show a 1.5% drop versus the fresh stable run. Seven reached the 220-token cap on both builds. One stable reply stopped after 33 tokens. Across those seven matched lengths, time per cycle fell 3.7% while draft acceptance fell from 47.9% to 45.8%. Open-ended code was timed without grading or execution.

[Per-request data](short.csv) includes the primer, which is excluded from these rates. All 12 repeats and four greedy controls reused all 4,127 input tokens. Each profile was measured in one server lifetime. PR #60 was already warm from the previous long tests, while stable and parallel each started fresh and received 20 one-token warm-ups. The varied study used a distinct ledger and seed per task on stable and parallel. A preliminary task on the PR #60 build ended at 66 tokens, before switching to this separate varied workload. It was excluded. Small differences in end-to-end performance are inconclusive.

### Repeat after the long workloads

Rerunning the same 12 sampled requests on the same parallel binary after the long tests yielded 44.59 tok/s. All 4,127 input tokens were still cached. Draft acceptance fell from 51.9% to 43.0%, so the engine needed 98.2 cycles per reply instead of 73.4 even though each cycle was faster. In the short CSV, `fixed` is the initial parallel run and `after` is the warm repeat.

In a [separate format check](format-control.csv), four sampled replies started with planning prose despite the request for source only and reasoning being disabled. Alternating that request with one specifying the first Python line (`from __future__ import annotations`) produced source-first replies on all four modified requests. The original prompt averaged 44.62 tok/s at 42.1% acceptance and the modified prompt averaged 59.68 tok/s at 57.5%. This changed the input and the output distribution. It is a diagnostic, excluded from all comparisons above. Other fresh and cached inputs both produced source-first replies, so these observations do not establish a broken KV restore. No server-side prompt changes were made.

### Long-context results

Aggregate cached sampled tok/s including HTTP overhead, with the same request hashes, lengths and cache hits as the previous study. Stable and PR #60 results come from that study. Each build used one trial except where indicated.

| Prompt per stream | Streams | Stable | PR #60 | Parallel |
|---|---:|---:|---:|---:|
| 64K | 1 | 53.34 | 56.15 | 58.23 |
| 128K | 1 | 45.55 | 53.45 | 56.22 |
| 128K | 2 | 52.68 | 76.81 | 76.60 |
| 128K | 4 | 79.07 | 107.92 | 108.40 |
| 362K | 1 | 33.01 | 47.64 | 45.47 |

The four-stream parallel result pools [five batches](four.csv) ranging from 100.35 to 115.25 tok/s. The initial batch is included once. Four repeats followed the final short run, with identical cache hits in each lane. At 362K each mode had three runs. Sampled throughput there trailed PR #60 by 4.6%, with draft acceptance down from 52.4% to 48.5%. Greedy throughput increased from 48.22 to 49.24 tok/s. All nine long retrieval responses matched their expected codes. The largest live input was 362,275 tokens. The 4M capacity check used direct KV reads and writes.

[Initial decode batches and 362K repeats](decode.csv) report wall tok/s, engine time per speculative cycle and acceptance percentage. [Per-request samples](long-samples.csv) have exact input and hit counts. [Cold retrieval](cold.csv) gives aggregate uncached tokens/s, median time to first content in seconds, and first-content spread in seconds. The size key 356 denotes the 362K workload. Four cold 128K streams started within 0.87 seconds of one another with 193.96 seconds median first-content latency. Prefill changed less than 1% versus both references.

### GPU timing and verification

[GPU timings](kernel.csv) are microseconds for a single lane of eight-head FP8 scoring **plus** exact top-2,048 selection. Both GPUs ran independently with the serving model stopped. The warmed microbenchmark used the seeded suite 36 fixture with a 131,328-row stride, one to eight verification rows and five starting positions. It timed CUDA graph replays with events, taking the median of seven groups of 100 calls after two warm-ups. At 4,096 prior tokens and four verification rows the PR #60 time fell from 64.76 to 17.35 µs on rank 0 and 65.11 to 17.42 µs on rank 1. At 131,072 prior tokens the respective times fell from 115.14 to 93.55 µs and 114.91 to 93.28 µs. These isolated figures exclude the rest of the model and inter-GPU communication.

All 213 GPU checks passed on each Spark and in a scalar control on the head. Tests cover both histogram sizes, first and last ranks in each populated bin, gaps and a million tied entries. The top-2,048 sets matched for all eight row counts. Both ranks passed full 16,384-page KV write/read and mirrored mapping checks. Image reading, tool use, four three-turn chats, prefix reuse and speculative restore checks passed.

### Reproduction

Use the [same guarded profile](../) on an idle server with fresh prompts. Run the short tests first, then the long tests. Set `BASE_URL` to the server root and `output` to a new directory for each build. A separate streaming retrieval primes each varied task. A 20-request one-token warm-up preceded each test group on the fresh deployments. Vision and cache validation ran before the long tests.

```bash
mkdir "$output"
bench=benchmarks/flash-tp2
python3 "$bench/short_dsa.py" "$BASE_URL" "$output/results.jsonl"
python3 "$bench/varied_dsa.py" "$BASE_URL" "$output/varied.jsonl"
python3 "$bench/dsa_bench.py" --skip-short "$BASE_URL" "$output/long.jsonl"
python3 "$bench/repeat_dsa.py" "$BASE_URL" "$output"
python3 "$bench/short_dsa.py" --warm "$BASE_URL" "$output/after.jsonl"
```
