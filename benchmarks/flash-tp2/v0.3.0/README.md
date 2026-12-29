# Experimental TP2 v0.3.0 prefill study

Two headless NVIDIA GB10 Sparks, NemoChonk Flash 422B A24B Preview FITQ2 at 3.5 bpw. Every build used four slots, 1,048,576 tokens per session, 4,194,304 pooled tokens, rank-1 Pixtral vision, 2,044 MiB of spark-attic per GPU, a 117 GiB startup check, a 5 GiB engine reserve and a 5 GiB sustained / 2 GiB emergency watchdog per host.

The [follow-up measurements](followup/) compare profile C with a shorter final prefill round and single-lane verification changes.

The [concurrent decode retest](concurrent/) compares six alternating trials per width, three scheduler overrides and a restart with the same TTFT policy.

## Results at four simultaneous requests

Cold prefill is aggregate input tokens/s. The last two columns give median time to first content across the four requests. Each entry is one batch. See [all widths and TTFT](throughput.csv) and [request hashes](input-hashes.csv). The input lengths and hashes agree across all four builds.

| Build | 4K | 16K | 64K | 128K | 64K TTFT | 128K TTFT |
|---|---:|---:|---:|---:|---:|---:|
| v0.2.0 | 2,321.3 | 2,489.6 | 2,441.2 | 2,391.6 | 107.40 s | 219.13 s |
| A · Mirror | 2,490.5 | 2,722.9 | 2,653.3 | 2,537.6 | 98.78 s | 206.47 s |
| B · A + split scoring | 2,476.1 | 2,738.2 | 2,655.3 | 2,572.6 | 98.69 s | 203.66 s |
| C · B + compact 12K | 2,487.8 | 2,733.2 | 2,755.0 | 2,709.2 | 92.61 s | 188.23 s |

Mirroring alone produced most of the gain at 16K. Splitting index scoring then added 0.6% at 16K and 1.4% at 128K. Compact scratch plus the larger batch added 3.8% at 64K and 5.3% at 128K over B, bringing 128K throughput 13.3% above the release. The larger batch changed how quickly the four requests received their first token. At 64K, median latency fell but the interval from the first to last stream starting increased from 1.45 s to 6.42 s. At 128K this interval grew from 1.33 s to 11.55 s. Even the last stream started earlier than the baseline. Small single-batch differences need confirmation.

**Comparison with Mia’s recipe.** In a [separate replay](additional.csv) of the [original four-request 16K workload](../optimization-trials.csv), C processed 65,527 uncached tokens at 2,746.4 tokens/s with a median TTFT of 21.30 s. All four answers and [request hashes](../throughput.csv) matched. This leaves a 5.35% gap to the archived 2,901.6 tokens/s with 1,638,400 KV tokens at upstream commit 8300e53. The upstream server was not restarted during this comparison. The extended 16K workloads in the table used a different seed and 65,508 tokens.

## Coding decode

Aggregate tokens/s for three distinct 400-token coding batches per width. Pooling uses total tokens after each first token divided by the sum of decode windows. The final column is the median of the three four-stream TTFT medians in milliseconds.

| Build | ×1 | ×2 | ×4 | ×4 first token |
|---|---:|---:|---:|---:|
| v0.2.0 | 47.13 | 70.76 | 100.61 | 297.8 |
| A · Mirror | 44.1 | 67.86 | 98.99 | 299.3 |
| B · A + split scoring | 44.09 | 68.65 | 98.43 | 302.2 |
| C · B + compact 12K | 44.4 | 67.3 | 101.32 | 299.3 |

The three-trial release numbers come from [v0.2.0](../v0.2.0/trials.csv). The fresh release run covered only trial zero. [All trial rates](coding.csv) show variability with sampled generation. C trailed the archived rates by 5.8% at one stream and 4.9% at two. At four it was 0.7% ahead. The coding prompts are short, below the mirror threshold. This experiment cannot attribute those decode differences to a prefill kernel. Temperature was 0.7 with reasoning disabled. We verified token counts, stream completion and silent tails. We did not execute or grade the generated code.

## Both ranks

Each pair gives head / worker. Utilization, SM clocks, GPU power and RDMA transmit rates cover the four-stream 128K batch. Available memory minima span each monitored run, including startup for A, B and C. [Samples summarized per workload](profiling.csv) omit rates where counters were unavailable. The worker sampler initially read inactive ports during the baseline. We used the active port counters where recorded.

| Build | GPU % | MHz | GPU W | TX GB/s | Min available GiB |
|---|---:|---:|---:|---:|---:|
| v0.2.0 | 95.85 / 95.76 | 2177.20 / 2177.10 | 51.64 / 55.52 | 3.16 / 3.15 | 6.51 / 7.14 |
| A · Mirror | 95.48 / 95.87 | 2173.60 / 2175.80 | 56.38 / 59.41 | 3.19 / 3.19 | 6.73 / 7.27 |
| B · A + split scoring | 95.63 / 95.38 | 2173.00 / 2173.90 | 56.23 / 59.17 | 3.31 / 3.30 | 6.74 / 7.25 |
| C · B + compact 12K | 95.36 / 95.71 | 2171.90 / 2172.70 | 58.26 / 61.27 | 3.45 / 3.45 | 6.02 / 6.61 |

The compact workspace saved 224 MiB per GPU at 12,288 rows. Net scratch growth over B was 519 MiB per GPU. We skipped 16,384 rows with the 4M pool. Projected extra scratch over B is about 1.2 GiB, which could consume the margin above the 5 GiB floor during a repeat of the prior release's 6.11 GiB low.

## Accuracy and scope

* All 28 fresh retrievals per build returned their exact priority codes. Each candidate matched four reference answers byte for byte, recognized an image, produced a valid tool call and passed native speculative cache restore tests.
* Four independent three-turn chats retained the correct answer on every turn. Each second turn reused 4,197 of 4,211 tokens. Three simulated tool histories per candidate reused over 99% on follow-up. See [follow-up results](toolcheck.csv).
* C also passed 14 native prefix-length and speculative retry checks, four independent 24,254-token inventory requests and a 174,675-token retrieval beyond the temporary mirror capacity. The offline pool check on each GPU wrote and read all pages, checked table reuse, and compared scattered KV and index scale data. We did not generate four simultaneous million-token sequences or evaluate broad model quality.

## Reproduction

Use the [guarded 4M configuration](../../../KV-SHARDING.md). The baseline ran v0.2.0. Candidates A and B used the same executable built from bfb4d7d. C used f97dc20. The switches are cumulative and remain opt-in.

| Profile | NC_SHARD_MIRROR | NC_SHARD_MIRROR_SP | NC_SHARD_COMPACT | MAX_BATCH |
|---|---:|---:|---:|---:|
| A | 1 | 0 | 0 | 8192 |
| B | 1 | 1 | 0 | 8192 |
| C | 1 | 1 | 1 | 12288 |

On the head, use a freshly started, idle server for each run. The extended runner warms up the server, checks uncached retrieval at 4K to 128K and coding at 1, 2 and 4 streams, then runs the archived 16K comparison and a single prompt beyond the temporary mirror limit. For prefill the timing window runs from the first request starting until the last stream emits content. TTFT uses each stream’s own start. The baseline and A/B measurements excluded those final two batches. The boundary check ran separately after the cache tests. The fresh baseline omitted the supplemental coding trials.

```bash
python3 benchmarks/flash-tp2/replay.py "$BASE_URL" --extended > results.jsonl
```
