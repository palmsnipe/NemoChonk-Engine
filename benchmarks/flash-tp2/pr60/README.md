# Flash TP2 experiment with the eight-head FP8 scorer

See the [parallel selector follow-up](parallel/) for the repeated 4K tests, controlled format check and longer-context confirmation.

On two GB10 Sparks, the largest repeatable gain came from generating replies after a long prompt was cached. At 362,275 prompt tokens, sampled throughput rose from 33.0 to 47.6 tok/s over three runs. Cold prefill improved by less than 1% across the measured workloads. Short prompts produced mixed results.

The candidate at `3898a6e` includes [rolliejg's PR #60](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/60) at `0bcb2e6`, forwards the grid multiplier to both ranks and logs the first wide dispatch. The scorer reuses an FP8 key tile across up to eight speculative rows. The baseline used the original `e37bc69` engine, identical to the engine in `tp2-v0.3.0` (`0ed24c4`). No weights changed.

## Cached coding throughput

Each entry is aggregate output tok/s including the cached prompt and HTTP overhead. Each synchronized batch generates 220 tokens per stream. Divide the batch token count by its longest request duration. Repeats pool tokens and durations. All sampled replies used temperature 0.7 with reasoning off. Greedy replies used temperature zero. The two modes have different cache histories, so compare builds within a mode.

| Prompt per stream | Streams | Stable sampled | Wide sampled | Change | Stable greedy | Wide greedy |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 1 | 56.6 | 52.6 | −7.2% | 47.8 | 51.4 |
| 64K | 1 | 53.3 | 56.2 | +5.3% | 51.3 | 53.1 |
| 128K | 1 | 45.5 | 53.4 | +17.3% | 42.5 | 50.2 |
| 128K | 2 | 52.7 | 76.8 | +45.8% | 50.1 | 69.1 |
| 128K | 4 | 79.1 | 107.9 | +36.5% | 74.7 | 90.6 |
| 362K | 1 | 33.0 | 47.6 | +44.3% | 32.8 | 48.2 |

Only the longest cached case had three trials per mode. All other rows had one batch per mode. The stable suite ran first. Different continuations affected speculative acceptance. At two sampled 128K streams, acceptance rose from 49.7% to 63.8% while engine decode time per MTP cycle fell 11%. At four streams the cycle took 125.4 ms on stable and 98.6 ms on wide. At 362K the corresponding single-stream times were 96.4 and 62.0 ms, despite slightly lower acceptance on wide.

For four simultaneous cold 128K prompts, median time to first content fell from 194.73 to 193.40 seconds. Aggregate prefill rose from 2,694 to 2,712 tok/s. The time between first and last stream starts went from 0.87 to 0.92 seconds. Single-stream cold retrieval at 362K took 154.79 and 153.87 seconds respectively.

## Checks and limits

* All 211 GPU checks passed on each Spark. Top-2,048 indices matched the scalar reference for one through eight rows. Both ranks passed the full 16,384-page pool test. The longest live prompt was 362,275 tokens. Four simultaneous full 1M prompts remain untested.
* All 10 cold retrieval answers matched the expected codes. Image reading, tool calling, multi-turn prefix reuse and speculative state restoration passed. Pixtral runs on the worker, so the head's local vision flag is false.
* Each build completed 34 requests in 22 batches. Request hashes, input counts, cache hits and generated lengths matched across builds. The 24 coding replies differed across builds. Even repeated greedy generations within the same build differed. This test measures speed and exact retrieval. It does not establish deterministic code output or equivalent coding quality. Generated code was neither executed nor graded.
* Both used FITQ2 3.5 bpw with [profile E2](../../../KV-SHARDING.md#experimental-prefill-options), 12,288-token batches, four slots, 1,048,576 tokens per slot, 4,194,304 pooled tokens, vision and 2,044 MiB of spark-attic on each rank. The 117 GiB startup check, 5 GiB reserve, 5 GiB sustained floor for four seconds and 2 GiB hard floor stayed enabled. Minimum sampled available GiB on head and worker were 5.07 and 5.59 for stable and 5.82 and 6.48 for wide. These snapshots do not establish a memory saving.

## Reproduction

Use the same guarded profile and a fresh, idle server for each suite. The wide build used `NC_DECODE_DSA_WIDE=1` and `NC_DECODE_DSA_H8_CTAS_MULT=2`. Confirm both ranks log the wide FP8 eight-head scorer. Setting `NC_DECODE_DSA_WIDE=0` before startup selects scalar scoring for diagnosis. To reproduce the baseline, use the stable binary.

From the repository root set `BASE_URL` to the server root without the API suffix. Run the following once with `profile=stable` and once with `profile=wide` after switching builds. Keep the same working directory for the results.

```bash
mkdir "$profile"
python3 benchmarks/flash-tp2/dsa_bench.py "$BASE_URL" "$profile/long.jsonl"
python3 benchmarks/flash-tp2/repeat_dsa.py "$BASE_URL" "$profile"
```

Run `python3 benchmarks/flash-tp2/report_dsa.py` to verify the paired inputs and generate the CSV files in `summary/`. The [decode results](decode.csv) include per-stream engine rates, aggregate wall rates, cycle times and draft acceptance. The [cold results](retrieval.csv) use total input divided by elapsed time to the last stream's first content. The [paired samples](samples.csv) contain exact token counts and output digests. The size key 356 identifies the longest synthetic workload, which tokenized to 362,233 cold tokens.
