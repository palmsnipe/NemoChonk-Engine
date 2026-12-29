# Flash TP2 direct replies

The control is the [parallel selector build](../parallel/) at `245fb4a`.
The candidate is `4977d62`. Both used the same two GB10s, FITQ2 checkpoint,
12,288-token prefill chunks, wide FP8 scoring and parallel selection.
The four slots have a 1,048,576-token limit each and share 4,194,304 paged
KV tokens. Vision runs on rank 1. Each rank mapped 2,044 MiB from
spark-attic. Startup checks, the 5 GiB engine reserve and both external
memory guards stayed enabled. The lowest sampled MemAvailable was
5.64 GiB on the head and 6.25 GiB on the worker during these tests.

## What changed

With reasoning disabled, adjacent thinking markers sometimes led to a
visible plan even when the request asked for Python source only. Raw
generation reproduced the symptom without another opening marker.
The API correctly counted zero designated reasoning tokens in those cases.
The new template puts one newline between the markers and saves the real
prefix before all three temporary tokens. It does not rewrite user
instructions, discard generated text or change the thinking-enabled template.

The [paired checks](format.csv) cover eight short coding tasks plus the
same 4K follow-up sampled and greedy. They use several off switches, with
and without history and a system prompt. Each JSON request has an immediate
streaming repeat. The control and candidate used matching request hashes.
These are 20 observations across nine distinct histories. A source-first
answer starts with a common Python construct, comment, docstring or code
fence after whitespace. This checks the opening, not the correctness of
the program or every subsequent token. The prompt hint cannot guarantee
that the model will never describe its reasoning.

The control started with source or a fence in 8/20 checks. The candidate
did so in 20/20 just after startup and 20/20 after the long tests. All
ten streaming repeats per pass hit the entire prompt. All three passes
reported no separate reasoning. The initial candidate probe ran on the
fresh server. The control probe ran on an already warm server.

## Timing

Cached sampled throughput in aggregate tokens per second, measured at
the client. For concurrent batches the denominator is the slowest
request's duration. For repeats it is the sum of batch durations.
Sampling uses temperature 0.7, top-p 1 and min-p 0.005, with a limit of
220 output tokens. The same HTTP inputs now have one extra prompt token.
The output distribution and number of accepted drafts can change.

| Prompt | Streams | Batches per build | Before | Blank line |
|---|---:|---:|---:|---:|
| 4K, same follow-up | 1 | 12 | 54.31 | 59.14 |
| 4K, different tasks | 1 | 8 | 46.25 | 52.52 |
| 4K, same follow-up after long runs | 1 | 12 | 44.59 | 55.92 |
| 64K | 1 | 1 | 58.23 | 60.56 |
| 128K | 1 | 1 | 56.22 | 57.31 |
| 128K | 2 | 1 | 76.60 | 75.13 |
| 128K | 4 | 5 | 108.40 | 112.03 |
| 362K | 1 | 3 | 45.47 | 51.77 |

The [two-stream confirmation](two.csv) adds four candidate batches.
With the initial result, these averaged 75.35 tok/s across five runs
(71.34 to 80.66). A cache refill after the later tests is excluded.
The previous 76.60 tok/s measurement is a single run within that range.
The four-stream candidate batches ranged from 108.60 to 116.93 tok/s.
The cold four-stream 128K median time to first content was 194.36 s with a
0.82 s spread (previously 193.96 s and 0.87 s). Cold prefill throughput
changed by less than 0.3% across the five workloads.

The strongest difference appeared in the short retest after long inputs.
Every sampled repeat hit the entire prompt on both builds. The candidate
accepted 52.9% of drafted tokens versus 43.0% previously. It took longer
per speculative cycle (55.37 versus 50.17 ms), but needed fewer cycles.
These are application timings. A different answer can change speculative
acceptance. Small differences, especially single batches, are inconclusive.
Greedy decode at 362K slipped from 49.23 to 48.42 tok/s.

[Matched results](decode.csv) include greedy controls and speculative
cycle times. [Request details](samples.csv) include input hashes, usage,
cache hits, format flags and timing. The [cold retrieval runs](cold.csv)
use one measured batch at each size, with 356 denoting the 362K input.
All nine long retrievals matched the expected codes. The largest live
prompt was 362,276 tokens. Capacity at 4M was checked by writing and
reading all 16,384 pages on both ranks, separately from generation.

## Validation

Both GPUs and the head's scalar control passed 213 kernel checks each.
All 80 Python tests passed. Four parallel three-turn chats gave all 12
expected replies. Both new and legacy cache boundaries passed the native
tests. Vision read BIRCH, automatic tool choice called record_word with
the right argument, and the four reference greedy replies were unchanged.
Three two-turn tool-history chats with high reasoning kept reasoning
enabled, answered correctly and reused over 99% of each follow-up.
Six additional direct tasks passed over JSON and SSE, ignoring spaces
in comparisons. These included arithmetic, JSON, a French prompt and
a phrase that could be mistaken for planning. Both Anthropic direct
checks passed. A high-effort arithmetic control returned the expected
answer and separate reasoning over both transports.

## Reproduce

Use an idle, dedicated two-Spark deployment with the guarded settings
[described here](../). Run the paired format probe on each build. Use a
separate empty output directory per run. The candidate received the
format probe before the short tests and again after the long workloads.
A primer precedes the measured short repetitions. For the varied and long
tests, use fresh retrieval prompts. The scripts save measurements only.

```bash
b=benchmarks/flash-tp2
mkdir "$out"
python3 "$b/direct_dsa.py" "$base" "$out/format.jsonl"
python3 "$b/short_dsa.py" --warm "$base" "$out/results.jsonl"
python3 "$b/varied_dsa.py" "$base" "$out/varied.jsonl"
python3 "$b/dsa_bench.py" --skip-short "$base" "$out/long.jsonl"
python3 "$b/repeat_dsa.py" "$base" "$out"
python3 "$b/short_dsa.py" --warm "$base" "$out/after.jsonl"
```

For the extra four-stream batches, repeat the 128K sampled cohort four
times after the short retest. Repeat the format probe and then the
two-stream cohort. Verify identical input hashes and full prompt hits on
the repeated sampled batches. The full run also included 20 single-token
warm-ups before the initial short suite and before long retrievals, with
vision, tool and cache validation between the two suites.

A cached-only repeat can be collected from the same benchmark module.
Run this from `benchmarks/flash-tp2` with `base` set as above. Use 4
for the first confirmation and 2 after the probes. If the cache has
evicted the prompt, exclude the first refill and check the next hit
counts before including any measurement.

```bash
python3 - "$base" 4 <<'PY'
import json, sys, time
from dsa_bench import cohort

width = int(sys.argv[2])
completed = 0
for attempt in range(5):
    try:
        batch = cohort(sys.argv[1], "NemoChonk-Flash-422B-A24B-Preview", 128, width, "sampled")
    except RuntimeError as exc:
        if attempt or "Cold follow-up" not in str(exc):
            raise
        continue
    if batch["reuse"] == 1:
        print(json.dumps(batch))
        completed += 1
    if completed == 4:
        break
    time.sleep(0.5)
assert completed == 4
PY
```
