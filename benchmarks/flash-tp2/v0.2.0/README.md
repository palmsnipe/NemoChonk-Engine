# Flash TP2 v0.2.0 on two DGX Sparks

We tested [tp2-v0.1.0](https://github.com/palmsnipe/NemoChonk-Engine/releases/tag/tp2-v0.1.0) and the six changes ending at [93c2621](https://github.com/palmsnipe/NemoChonk-Engine/commit/93c26212877b2b5668fdb27cd01d22cbbaf6bcb7) on December 28, 2026. Both runs used [Profile B](../../../KV-SHARDING.md) with the same Flash 422B A24B Preview FITQ2 3.5 bpw checkpoint. The baseline ran first. Each build started with a fresh server. The CSV labels `ref` and `pr` identify the baseline and candidate.

## What changed for agents

| Workload | v0.1.0 | v0.2.0 |
|---|---:|---:|
| Cached input on the next turn after ten tool calls | 0 of 15,691 | 15,960 of 15,985 (99.84%) |
| Median time to first token on that turn | 2,359 ms | 122 ms |
| Direct chat, second-turn cache hit rate | 99.67% | 99.67% |
| Direct chat, second-turn median time to first token | 386 ms | 411 ms |
| Decode after restoring a tool header | 32.37 tok/s | 51.61 tok/s |

**History reuse.** [Cache results](cache.csv) include three independent synthetic histories. Each contained ten tool calls and results with client-supplied reasoning. We returned the assistant response and its reasoning to the API and asked for the six-digit result again. The tokenizer now retains prior reasoning across user turns, so rendered token counts differ between versions. The rate is cached input divided by total input across all three follow-ups. All three were correct on both builds. TTFT includes the wait until the first reasoning or visible content token. Clients that omit or rewrite history may see different results. Four ordinary three-turn chats already had high reuse.

**Resumed decoding.** In a separate native test we forced a tool header, resumed with a tool result and requested 192 greedy tokens for each of three seeds. Both builds reused 100 tokens per request. GPU drafting resumed on the candidate, with 285 of 554 proposed tokens accepted, versus zero proposed on the baseline. Rates use total output divided by summed engine decode time. [Per-seed results](resume.csv) include the output hash comparison. This measures a specific restore path. It does not predict speed across an entire coding session.

## Cold prompts

| Requests | Coding decode v0.1.0 → v0.2.0 | Coding TTFT | 16K prefill |
|---:|---:|---:|---:|
| 1 | 44.02 → 47.13 tok/s | 207 → 212 ms | 2,535 → 2,522 tok/s |
| 2 | 68.61 → 70.76 tok/s | 246 → 247 ms | 2,529 → 2,515 tok/s |
| 4 | 99.45 → 100.61 tok/s | 298 → 298 ms | 2,476 → 2,516 tok/s |

[Summary](throughput.csv) · [Individual trials and request hashes](trials.csv) · [Replay script](../replay.py)

The two builds received identical cold requests. After warm-up, each concurrency ran three seeded coding batches at temperature 0.7 with thinking off and 400 output tokens per request. Aggregate decode excludes each stream’s first token and pools elapsed time from the earliest first token to the last response closing. Coding TTFT is the median of the three batch medians. We checked stream completion without running or grading generated code.

The 4K and 16K retrieval tests each used one greedy batch per concurrency. All 14 codes were correct on both builds. Effective prefill divides total prompt tokens by time from the first request start to the last stream’s first token, including scheduling and HTTP overhead. With so few batches, small performance differences are inconclusive. These results compare the combined changes and cannot isolate one PR.

On an isolated, idle server, run `python3 benchmarks/flash-tp2/replay.py "$BASE_URL"` from the repository root with the HTTP root URL, omitting `/v1`. Use [the native restore test](../../../tests/mtp_restore.py) to check drafting after a cache restore. It evicts global prefix entries, so reserve it for an isolated server. The synthetic history and 192-token runs above were separate experiments.

## Validation and limits

- Both builds used four slots, 1,048,576 tokens per request, 4,194,304 shared KV tokens, an 8,192-row prefill batch limit, worker vision and 2,044 MiB of spark-attic per rank. Query overlap and packed prefix reads were on. Paired speculative verification was off.
- The 117 GiB startup check on each node, 5 GiB reserve and external watchdogs stayed in place. The lowest sampled available RAM on the candidate was 6.11 GiB on the head and 7.19 GiB on the worker. Both ranks passed full-pool write, read, copy and release checks. Four simultaneous million-token prompts and forced live exhaustion remain untested.
- The candidate passed 211 GPU checks, four host test suites and 78 Python tests. Vision OCR, tool calls and the cache tests passed. Four independent requests with 24,254 tokens each returned their distinct codes. All four short greedy answers matched the baseline byte for byte.
- **Repeatability limitation.** All three 192-token replies changed between builds. Within the candidate, cold and restored runs shared the first 32, 58 and 58 tokens respectively before diverging at temperature zero. All 18 final codes in a separate six-case check were correct across cold, restored and repeated requests, though reasoning varied. [Repeatability results](repeatability.csv) include token hash prefixes. Blank fields mark metrics outside that test. We have not established when the variation began.
