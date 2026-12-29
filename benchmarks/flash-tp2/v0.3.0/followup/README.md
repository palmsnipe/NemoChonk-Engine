# Single-stream decode and concurrent TTFT

Experiments on two GB10 Sparks, Flash FITQ2 at 3.5 bpw. The [first study](../) describes the hardware and configuration. The deployed baseline for this follow-up was its 12,288-row profile C. E adds `NC_SHARD_TAIL=1 NC_SHARD_PAIR_SINGLE=1`. The release control (`refcheck0`) used the v0.2.0 engine with 8,192-row batches. All three profiles kept four slots, 1,048,576 tokens per session, 4,194,304 pooled tokens, rank-1 vision and 2,044 MiB of spark-attic per rank.

## Time to first token

Each row is a cold streaming batch of four, using [identical requests](../input-hashes.csv) on C and E. The spread is the interval between first and last nonempty stream events across the four starts. Median TTFT uses each request’s own start. The last pair times the entire interval from launching the first request to receiving content from all four.

| Input per stream | Spread C → E | Median TTFT C → E | All started C → E |
|---|---:|---:|---:|
| 4K | 4.96 → 4.98 s | 4.10 → 4.11 s | 6.58 → 6.59 s |
| 16K | 5.13 → 0.91 s | 21.40 → 24.05 s | 23.97 → 24.50 s |
| 64K | 6.42 → 1.06 s | 92.61 → 96.24 s | 95.83 → 96.77 s |
| 128K | 11.55 → 0.91 s | 188.23 → 194.78 s | 194.02 → 195.25 s |

The scheduler processed each remaining large chunk in turn. The 128K prompts left approximately 8,500 tokens each after ten full 12K chunks. E does most of that work in the preceding round and leaves only 1–256 tokens before each text boundary. Direct-answer markers keep their own checkpoint. There is no timer or output buffering. The policy only applies before decode starts, when similar prompts with at least 8,192 tokens are within their last batch.

Choose this option for synchronized starts. Leave it off to get earlier responses from the first few streams. The narrower spread cost 0.6–2.2% throughput at 16K–128K with four streams. [All batches](batches.csv) include one measurement per length and width. Long prompt throughput on E remained above the 8K-batch release (2,692 vs 2,392 tokens/s at 128K ×4).

## Decode

The three-trial sampled result at one stream originally fell from 47.13 to 44.40 tokens/s. A fresh nine-run comparison measured 45.66 on the release and 45.52 on C. Six cold requests on C were 1.7% slower, and three repeats were 2.5% faster. Draft acceptance and the sampled output varied even with matched request seeds.

E pairs the two groups of query heads in a single kernel for short single-lane verification graphs. The sharded cache still lives with its original owners. The long-context path and multi-lane graphs retain their original dispatch. Use the same guarded configuration as profile C, with the two extra switches above. Both are optional and disabled by default.

| Build | Sampled cold ×6 | Sampled cached ×3 | Sampled pooled | Greedy ×4 |
|---|---:|---:|---:|---:|
| v0.2.0 rerun | 46.14 | 44.73 | 45.66 | 45.67 |
| C | 45.36 | 45.84 | 45.52 | — |
| E | 46.77 | 45.07 | 46.19 | 44.04 |

Each independent coding session generated 400 tokens. We timed from first emitted content to stream close and excluded the first token from decode throughput. The nine sampled runs used temperature 0.7. C ran first on the existing server. Then the release control and E ran on separate restarts. In this sample, E accepted 44.26% of GPU drafts versus 42.93% on C. Small speed differences at this sample size can reflect sampling variability. The archived 5.8% single-stream slowdown did not persist in the larger comparison.

[Per-request measurements](single.csv) include truncated hashes of the generated text. [Pooled rates](summary.csv) show cold and cached results separately. The four 400-token greedy coding outputs differed across the two builds. A [similar issue](../../v0.2.0/repeatability.csv) occurred on earlier builds.

In a [second replay](confirmation.csv) on E without restarting, 0 of four long greedy coding outputs had identical hashes. Sampled decode measured 47.64 tokens/s across nine requests and greedy decode measured 46.29 tokens/s. These results do not isolate a causal speedup from pairing alone.

The [original three-trial coding suite](coding.csv) measured 45.19 / 65.32 / 96.64 tokens/s at 1 / 2 / 4 streams on E, versus 44.40 / 67.30 / 101.32 on C. These shorter runs do not show a general decode speedup. In a separate replay of the archived 65,527-token input batch, E reached 2,618 tokens/s with 1.12 s spread, versus 2,746 tokens/s and 5.12 s on C. This was a larger throughput penalty than on the extended 16K batch.

## Checks

* Both GPUs ran the same binary built from the changes in efc61ce. Both passed full-pool read/write, copy and page-reuse checks. The paired attention kernel matched sequential attention bit for bit. The four host suites, 211 CUDA checks and 78 Python tests passed.
* E returned all 28 cold retrieval answers correctly, matched four short reference answers and passed OCR, tool calling, 14 native cache boundary checks and four independent three-turn conversations. Three tool-history follow-ups reused 99.84% of prompt tokens. Generated coding outputs were not executed or graded.
* Both watchdogs remained active. Minimum observed available memory during the monitored run was 5.95 / 6.52 GiB. Startup check 117 GiB, reserve 5 GiB, sustained floor 5 GiB and emergency floor 2 GiB remained unchanged. The largest batch held four 128K prompts. Full-pool testing does not exercise four simultaneous 1M generations.

Use each runner on a separate idle, freshly started server to avoid cached inputs. The single-stream runner verifies the six cold and three repeat cache counts, followed by four greedy generations. It emits hashes and counters, never the generated code.

```bash
python3 benchmarks/flash-tp2/replay.py "$BASE_URL" --single
python3 benchmarks/flash-tp2/replay.py "$BASE_URL" --extended
```
