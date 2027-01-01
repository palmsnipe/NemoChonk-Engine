# Flash FITQ2 on two DGX Sparks

These measurements cover the same pair of headless GB10 systems and the same FITQ2 3.5 bpw weights, four slots, 1,048,576-token session limit and rank-1 vision. Each sharded profile borrowed 2,044 MiB per rank from spark-attic. All profiles used a 5 GiB engine reserve and the same external memory watchdogs.

The [latest 3.5 bpw comparison](mia-d791b4d/) measures Mia's d791b4d against the previous and updated 4M forks, including multi-turn cache retention after long prompts.

The [experimental upstream integration](upstream-64/) compares #64, #72, #68 and CUDA correctness fixes against v0.4.0 and Mia’s main branch. It includes cold and cached 128K requests.

See the [v0.4.0 release benchmarks](pr60/direct/) for paired reasoning-off checks and cached coding performance, the [parallel selector tests](pr60/parallel/) for kernel timings and the [eight-head decode study](pr60/) for cached replies through 362K tokens and cold retrieval on the same prompts.

For 4M prefill results up to four concurrent 128K requests, see the [v0.3.0 study](v0.3.0/), [stream timing](v0.3.0/followup/) and [concurrent decode retest](v0.3.0/concurrent/).

See the [v0.2.0 comparison with v0.1.0](v0.2.0/) for tool-call recovery and cache reuse. The studies below cover the original v0.1.0 profiles.

## Matched workloads

[throughput.csv](throughput.csv) contains one batch per workload and concurrency for each profile. The upstream run is [MiaAI-Lab at 8300e53](https://github.com/MiaAI-Lab/NemoChonk-Engine/commit/8300e537c9aa4bb173a377a2aa1d9ed9573b34b1). The two intermediate rows per workload use sharding before the direct-answer fix. `sharded-4m-prefix` is the prefix-fix baseline at `2ed3978`. The final run reused the live deployment. The recorded input cache count was zero for each coding and cold retrieval batch. The counts and request hashes were checked against the saved upstream run. The SHA-256 values identify the sorted JSON request bodies before inserting the model ID.

* **Coding** uses independent Python tasks, temperature 0.7, reasoning off and 400 generated tokens per request. Aggregate decode is total output minus one first token per stream, divided by elapsed time from the first nonempty stream event to the last response closing. Generated code was not executed or graded.
* **Retrieval** uses greedy generation, reasoning off and a single six-digit code embedded in synthetic records. The cold 4K and 16K batches use distinct prompts. The changed-suffix control appends a new instruction to the four 4K prompts. Effective prefill is total uncached input divided by time from first request start until every stream has emitted its first token. Median TTFT measures per-request latency. The two statistics have different denominators.
* The runner used streaming HTTP on the head, a start barrier, a warm-up at each concurrency, and generation counters to check for unrelated load. Timing differences across single batches are indicative. No full million-token inference run was performed.

## Continuation experiment

[direct-chat.csv](direct-chat.csv) compares **two sharded 4M builds**. The pre-fix build is `sharded-4m`. The first implementation of the fix is `intermediate-split`. It queued marker tokens behind other cold prompts. The final implementation gives them the next prefill turn. The repeat uses fresh IDs. The long test uses a single chat.

[The live test](../../tests/flash_direct_chat.py) sends three turns per conversation with greedy streaming and checks the returned code. Replay on an isolated server with `python3 tests/flash_direct_chat.py "$BASE_URL" --tag flash-direct-r1`. Use `--baseline` on the pre-fix build to measure misses without requiring cache hits. Use fresh tags when repeating a run. The unmodified upstream server was not separately measured with this conversation script.

[Configuration, tests and limitations](../../KV-SHARDING.md)

## Sharded optimization trials

The best four-stream result came from combining query transfer overlap and two-stage prefix batching. Paired speculative verification remains experimental. See [switches and safety requirements](../../KV-SHARDING.md#experimental-throughput-switches) and [per-batch data](optimization-trials.csv).

| Profile | Coding ×1 | Coding ×2 | Coding ×4 | ×4 first token | Cold 16K ×1 | Cold 16K ×2 | Cold 16K ×4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mia upstream, 1,638,400 tokens | 46.57 | 67.61 | 99.24 | 275 ms | 2,914 | 2,901 | 2,902 |
| Previous 4M with prefix fix, one trial | 45.39 | 65.29 | 97.38 | 666 ms | 2,524 | 2,463 | 2,463 |
| A · Query overlap | 44.60 | 65.90 | 93.65 | 653 ms | 2,537 | 2,528 | 2,474 |
| B · A plus prefix batching | 44.64 | 69.76 | **101.61** | **294 ms** | 2,540 | 2,533 | 2,453 |
| C · B plus paired verification | 49.49 | 68.41 | 97.68¹ | 303 ms | 2,532 | 2,529 | 2,464 |

Rates are aggregate tokens/s. Coding rates pool output after the first token over the sum of the measured decode windows. The first-token column is the median of the batch medians. Coding used three distinct seeded workloads per concurrency except the previous 4M reference. The upstream comparison uses the archived three-trial suite, which differs from the single upstream batch in throughput.csv. Cold prefill uses a single retrieval batch at each width. The request hashes matched and uncached input counts were checked. Runs took place sequentially. The small differences from upstream need more trials to establish a reliable lead.

* A used engine eb33d06 with `NC_SHARD_ATTN=1`. B and C used 2a760f9 with `NC_SHARD_ATTN=1 NC_SHARD_PACK=1`. Only C enabled `NC_SHARD_SPEC=1`. The first attempted B run stalled during a four-lane batch. We excluded it and fixed the graph eligibility mismatch between the head and worker before restarting B from scratch.
* A to B reduced the median four-request coding TTFT by 55%. In all three B coding batches, the first token of each of the four streams arrived within 0.7 ms of the others. In a separate four-chat test with 197 prompt tokens each, the median time to first content on the second turn fell from 352 to 148 ms with 195 of 209 tokens reused. The longer chat test still reused 4,199 of 4,213 tokens.
* Cold 16K throughput at four streams remained about 15% below upstream. The four-slot 4,194,304-token pool, 1,048,576 per request, vision on rank 1, 8,192-row maximum prefill batch, 2,044 MiB attic allocation per rank and all guard thresholds were held constant across A, B and C. The lowest sampled available memory during B startup and primary checks was 6.87 GiB on rank 0 and 7.38 GiB on rank 1.
* Each completed configuration returned all 14 cold retrieval codes and all four changed-suffix codes correctly and matched the four upstream greedy reference answers. Vision OCR, tool calling, cache-boundary and multi-turn checks passed. The paired CUDA attention test matched two independent calls bit for bit across ragged lane lengths. These checks do not establish broad coding quality or validate four simultaneous million-token generations.

¹ C's first four-stream trial included a stream that reported 400 tokens but emitted only 132 visible characters, followed by 11.36 seconds of silence. The recorded rate includes that suspect trial. The other two four-stream trials ran at 98.7 and 95.8 tokens/s. Thirteen additional requests did not reproduce the stall. C's single-stream result also varied from 45.0 to 58.8 tokens/s. Across coding trials 1 and 2, accepted drafts as a fraction of drafted tokens were 47.1%, 48.4% and 46.1% for A, B and C respectively. Trial 0 lacked separate draft counters for each coding batch.

### Post-restart checks

The pair was returned to B and passed OCR, tool calling, three-turn cache reuse and four independent 24,254-token retrieval requests. In a separate 13-request streaming replay on B, one response stopped delivering content after 158 characters, 11.20 seconds before closing, despite reporting 400 tokens. No such gap occurred in B's 21 timed coding requests. The issue can occur with paired verification disabled. Twelve subsequent direct engine requests each returned 400 tokens and normal-length output, so those runs alone could not identify the cause. Treat these rates as engine throughput. They do not measure useful code delivered to the user. The replay script now rejects long silent endings.

### Streaming correction (768578a)

On B, continuing the job-scheduling prompt from the last visible sentence reproduced the symptom in two of four streams. Both traces began with a stray Tekken `[TOOL_CALLS]` token followed by Python source. The HTTP parser waited for `[ARGS]` and discarded the source at the token limit. The original timed runs had no raw token traces, so their exact cause cannot be proved retrospectively.

The frontend now checks the first automatic call header before switching to tool parsing. Replaying the two captured failures returned all 1,773 and 1,700 characters respectively, up from zero after the supplied prefix. Across 16 further live continuations, all visible text matched the decoded engine output after excluding control markers. Three replies reached EOS early. This check measures delivery, not code quality.

[Per-stream results](streaming-validation.csv) include only timing and output counts, with zero-based batch and lane numbers. After restarting only the frontend, the LAN endpoint completed 13 coding requests (batches of 4, 1, 4 and 4) and four continuations. All 17 reached 400 tokens. The largest gap between visible chunks was 138 ms and the longest delay from last content to stream close was 51 ms. These checks exclude time to first token. Vision OCR, streamed tool calls, three-turn cache reuse and four independent 24,254-token retrievals passed. The historical throughput measurements above are unchanged.

### Repeating the measurements

Run on a freshly started, idle server. Supply a base URL without the API suffix. The runner uses the standard library, generates the matched request bodies, and checks retrieval answers, cold caches, stream endings and generation counters. It rejects coding responses with more than one second of trailing silence. It never executes generated code.

```bash
python3 benchmarks/flash-tp2/replay.py "$BASE_URL" > replay.jsonl
python3 tests/flash_direct_chat.py "$BASE_URL" --tag fresh-short --rows 12
python3 tests/flash_direct_chat.py "$BASE_URL" --tag fresh-long --rows 320
```

The replay omits the separate smoke, changed-suffix and cache tests between coding rounds. These can affect warm-up and timing. Use fresh chat tags when rerunning on the same server.
