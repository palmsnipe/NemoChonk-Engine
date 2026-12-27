# Flash FITQ2 on two DGX Sparks

These measurements cover the same pair of headless GB10 systems and the same FITQ2 3.5 bpw weights, four slots, 1,048,576-token session limit and rank-1 vision. Each sharded profile borrowed 2,044 MiB per rank from spark-attic. All profiles used a 5 GiB engine reserve and the same external memory watchdogs.

## Matched workloads

[throughput.csv](throughput.csv) contains one batch per workload and concurrency for each profile. The upstream run is [MiaAI-Lab at 8300e53](https://github.com/MiaAI-Lab/NemoChonk-Engine/commit/8300e537c9aa4bb173a377a2aa1d9ed9573b34b1). The two intermediate rows per workload use sharding before the direct-answer fix. `sharded-4m-prefix` is the final engine at `2ed3978`. The final run reused the live deployment. The recorded input cache count was zero for each coding and cold retrieval batch. The counts and request hashes were checked against the saved upstream run. The SHA-256 values identify the sorted JSON request bodies before inserting the model ID.

* **Coding** uses independent Python tasks, temperature 0.7, reasoning off and 400 generated tokens per request. Aggregate decode is total output minus one first token per stream, divided by elapsed time from the first nonempty stream event to the last response closing. Generated code was not executed or graded.
* **Retrieval** uses greedy generation, reasoning off and a single six-digit code embedded in synthetic records. The cold 4K and 16K batches use distinct prompts. The changed-suffix control appends a new instruction to the four 4K prompts. Effective prefill is total uncached input divided by time from first request start until every stream has emitted its first token. Median TTFT measures per-request latency. The two statistics have different denominators.
* The runner used streaming HTTP on the head, a start barrier, a warm-up at each concurrency, and generation counters to check for unrelated load. Timing differences across single batches are indicative. No full million-token inference run was performed.

## Continuation experiment

[direct-chat.csv](direct-chat.csv) compares **two sharded 4M builds**. The pre-fix build is `sharded-4m`. The first implementation of the fix is `intermediate-split`. It queued marker tokens behind other cold prompts. The final implementation gives them the next prefill turn. The repeat uses fresh IDs. The long test uses a single chat.

[The live test](../../tests/flash_direct_chat.py) sends three turns per conversation with greedy streaming and checks the returned code. Replay on an isolated server with `python3 tests/flash_direct_chat.py "$BASE_URL" --tag flash-direct-r1`. Use `--baseline` on the pre-fix build to measure misses without requiring cache hits. Use fresh tags when repeating a run. The unmodified upstream server was not separately measured with this conversation script.

[Configuration, tests and limitations](../../KV-SHARDING.md)
