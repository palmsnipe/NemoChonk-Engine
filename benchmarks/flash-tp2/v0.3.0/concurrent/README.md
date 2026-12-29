# Concurrent decode on two Sparks

The [earlier three trials](../followup/coding.csv) suggested a slowdown after synchronizing the last prefill round (profile E). Rerunning exactly the same requests on the same binary changed the result. The first rate column compares those same three batches per width. The final column expands to six.

| Profile | Streams | First three, aggregate tok/s | All six, aggregate tok/s |
|---|---:|---:|---:|
| C, before synchronized starts | 2 | 67.30 | — |
| C, before synchronized starts | 4 | 101.32 | — |
| E, original measurement | 2 | 65.32 | — |
| E, original measurement | 4 | 96.64 | — |
| E, same process retested | 2 | 69.53 | 69.24 |
| E, same process retested | 4 | 98.49 | 99.88 |
| E2, E after restart | 2 | 66.80 | 67.76 |
| E2, E after restart | 4 | 99.69 | 99.78 |

Across both six-trial runs the unchanged configuration delivered **68.49 and 99.83 tok/s**. For only the original three batches, pooling the two replays gives 68.14 and 99.09. A small loss at four streams is still possible. The old C control had only three trials and there was no fresh C restart in this experiment.

## What affects the comparison?

The short coding prompts never enter the long-prompt final-round policy. The paired-attention path is limited to one-lane graphs. Both GPUs held about 2.17–2.18 GHz during the original C and E coding batches. Across the [36 paired streams](hashes.csv), all request hashes matched and all generated text hashes differed between E and E2, even with the same seeds. Acceptance and the time spent finishing the last stream varied. At two streams the last stream ran alone for 3.26% of the total decode window on E and 8.04% on E2. The measurements cannot establish a single cause.

The sampler uses temperature 0.7, top-p 1 and min-p 0.005 with reasoning disabled. Each stream emits 400 tokens. For each width, sum 399 tokens per stream and divide by the sum of the batch durations from the earliest nonempty event to the last stream close. This includes the tail after the first stream finishes. Zero cache hits and no competing generation were required. Generated code was not graded.

## Scheduler experiments

All settings below apply on top of [profile E](../followup/). One variable changed per restart. The process order was E, F, G, H, E2. E was already warm. Each fresh launch went through the same functional checks. Before each sample set we issued 20 one-token warmups to displace prior short prompts. We alternated the order of two and four streams across trials.

| Configuration | 2 streams | 4 streams |
|---|---:|---:|
| E, baseline | 69.24 | 99.88 |
| F, `NC_STOCH_COPY_CONC_MIN_LEN=99` | 68.99 | 99.69 |
| G, `NC_V7_MULTI_RHO_SCALE=0.8` | 69.31 | 99.72 |
| H, `NC_V7_MULTI_RHO_SCALE=1.2` | 66.85 | 100.27 |
| E2, restored | 67.76 | 99.78 |

A copy draft in a single lane can block the fused graph for the whole batch. F prevented concurrent stochastic copies, but removing them gave no consistent benefit. G made the scheduler more willing to spend time verifying additional draft tokens. H favored shallower drafts. Neither produced a convincing gain at both widths. Leave these overrides unset. The [trial data](trials.csv) and [summary](summary.csv) include draft counts, accepted copies, finish gaps and the final single-stream tail. Deltas in the summary use the six-trial E baseline.

One two-stream G batch (trial 5) failed the visible 400-token requirement despite HTTP 200. We excluded that attempt and reran the identical cold batch once. The original check did not distinguish an early stop from empty visible output. The runner now reports finish reason, token count and visibility without printing generated content.

Run on an idle server with cold prompts. The runner uses synthetic workloads and rejects cache hits, competing generation and incomplete streams.

```bash
python3 benchmarks/flash-tp2/replay.py "$BASE_URL" --multi
```

## First-token timing with four streams

All twelve [cold retrievals](starts.csv) returned the correct answer. Their input hashes matched the original C and E batches. The spread measures the gap from the first stream to emit content to the last one to start. Median TTFT measures the wait from each request. Synchronizing the starts increases that median compared with C.

| Tokens per prompt | Spread C | Spread E | Spread E2 | Median TTFT E2 | E2 prefill tok/s |
|---|---:|---:|---:|---:|---:|
| 16K | 5.13 s | 0.91 s | 0.91 s | 23.98 s | 2,671 |
| 64K | 6.42 s | 1.06 s | 1.07 s | 96.19 s | 2,729 |
| 128K | 11.55 s | 0.91 s | 0.90 s | 194.70 s | 2,693 |

Run the four-stream 16K, 64K and 128K retrieval cases from `--extended` in that order. The largest batch processed 525,638 prompt tokens. This checks the timing policy and output correctness at those lengths. It does not exercise four full million-token generations.

After long prefill we displaced the retrieval prompts with short warmups and replayed the [first three trials](after-prefill.csv). Two-stream decode went from 66.80 to 66.26 tok/s. Four-stream decode went from 99.69 to 99.74 tok/s. The heavy prefill did not reproduce the original four-stream drop.

## Deployment checks

The engine stayed at efc61ce with matching binary hashes on both Sparks. The running E2 configuration uses 12,288-row prefill, four slots, 1,048,576 tokens per session and 4,194,304 shared KV tokens. Both ranks mapped 2,044 MiB each through spark-attic. We verified vision on the worker through the API with OCR and a tool call. Four short reference answers matched, MTP restore passed, four three-turn chats retained their expected answers and the three tool-history continuations each reused over 99% of their prompt tokens.

The [single-stream control](single.csv) measured 47.38 tok/s across six cold requests, 44.53 across three cached repeats, 46.39 pooled and 44.10 across four greedy requests. The native cache test passed with 14 MTP checks. Both external guards were active at completion. The 117 GiB startup check, 5 GiB reserve, sustained 5 GiB floor for four seconds and 2 GiB emergency floor were unchanged. The lowest sampled available memory on E2 was 6.09 GiB on rank 0 and 6.58 GiB on rank 1.
