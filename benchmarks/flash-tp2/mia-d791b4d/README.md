# Flash TP2 with Mia's FITQ2 changes

For four concurrent coding sessions the updated fork delivered **116.3 tok/s** in aggregate, up from 110.8 before integration. Mia's engine delivered 95.6 tok/s and was faster at cold 16K prefill. The fork retains 2.56 times the shared KV capacity. These are measurements of complete profiles. Differences of a few percent can reflect run variation.

| Build | Streams | Coding tok/s | Reasoning tok/s | 4K prefill tok/s | 4K TTFT s | 16K prefill tok/s | 16K TTFT s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous fork | 1 | 60.2 | 48.3 | 2,552 | 1.60 | 2,796 | 5.86 |
| Mia | 1 | 46.4 | 47.0 | 2,788 | 1.47 | 3,103 | 5.28 |
| Updated fork | 1 | 58.2 | 48.3 | 2,764 | 1.48 | 3,100 | 5.29 |
| Previous fork | 2 | 87.8 | 71.5 | 2,503 | 2.45 | 2,707 | 11.92 |
| Mia | 2 | 68.3 | 73.4 | 2,716 | 2.95 | 3,116 | 10.45 |
| Updated fork | 2 | 89.3 | 72.9 | 2,709 | 2.26 | 2,983 | 10.79 |
| Previous fork | 4 | 110.8 | 105.3 | 2,480 | 4.10 | 2,707 | 23.66 |
| Mia | 4 | 95.6 | 108.3 | 2,705 | 5.87 | 3,117 | 20.87 |
| Updated fork | 4 | 116.3 | 106.1 | 2,689 | 3.79 | 2,979 | 21.43 |

## Profiles and checks

All runs used the same Flash Preview FITQ2 3.5 bpw checkpoint, two headless DGX Sparks, dual-rail RDMA, four slots, 1,048,576 tokens per session, batch limit 12,288 and vision on rank 1. Both nodes required 117 GiB available before startup, a 5 GiB engine reserve and external watchdogs with a 5 GiB floor for four seconds and a 2 GiB emergency threshold.

* `before` is the running experimental fork at `9facc77`. `candidate` is `ed50f45`. Both use [the sharded profile](../../../KV-SHARDING.md) with 16,384 pages (4,194,304 shared tokens), 2,044 MiB of spark-attic for KV per rank and 16 saved prompt states. The new build reached sampled minimum available memory of 6.18 and 6.66 GiB during the main test.
* `stock12` is unmodified [Mia main](https://github.com/MiaAI-Lab/NemoChonk-Engine/commit/d791b4d6587b24cd30e1adcbe8e4a6c071ebd78a) with 6,400 pages (1,638,400 shared tokens) and opt-in `NC_SPARK_ATTIC=1` backing 64 saved states with 1,808 MiB per rank. Its sampled minima were 9.55 and 7.39 GiB. Each request has the same ceiling, but four full-length chats exceed this pool.
* On the fork, `NC_TP2_SHARD=1` already uses the display allocation. Leave upstream `NC_SPARK_ATTIC` unset. The launcher rejects double allocation. Use the following switches with the guarded sharded profile.

```bash
export NC_TP2_SHARD=1 NC_KV_POOL_PAGES=16384 MAX_BATCH=12288
export NC_SHARD_ATTN=1 NC_SHARD_PACK=1 NC_SHARD_SPEC=0 NC_SHARD_COMPACT=1
export NC_SHARD_MIRROR=1 NC_SHARD_MIRROR_SP=1 NC_SHARD_PAIR_SINGLE=1 NC_SHARD_TAIL=1
export NC_DECODE_DSA_WIDE=1 NC_DECODE_DSA_H8_CTAS_MULT=2
export NC_FITQ2_MOE_M128=1 NC_FITQ2_MOE_W2_NOATOMIC=1 NC_FLASH_V7_FUSED_MULTI=1 NC_TP2_DISPATCH_LOG=1
```

The first integration stalled on 16K input. The final engine orders sharded transfers after the owned-wide all-gather on the same fabric. It also handles malformed tool markers without dropping subsequent text. Host tests passed with one optional real-tokenizer fixture skipped. The final build passed 160 Python tests and 290 GPU checks per rank, including paired attention agreement. Each rank passed a full physical pool write/read, mirror, copy and release test. This tests capacity separately from inference. Four simultaneous million-token prompts were not run.

All three builds passed 42/42 cold exact-answer retrieval requests plus arithmetic, OCR and tool-call checks. In the final build a 174,676-token retrieval took 58.14 seconds to first token cold and 78 ms on exact replay with every prompt token cached. Both returned the expected answer.

## Multi-turn regression

The first working merge (`candidate-weighted`, `7cdeaf8`) lost one of eight follow-up prefixes after the throughput suite. Long prompts could displace recent short conversations in the small saved-state bank. Only metadata replacement on the sharded path now favors the least recently used unpinned entry for eviction. This can discard an older long chat sooner. Physical page eviction is unchanged.

In the dedicated 16K-to-4K switch, reuse improved from 4/8 to 8/8 follow-ups and median follow-up TTFT fell from 3.30 to 0.42 seconds. All 48 answers and all 32 follow-up cache checks passed on the final build. Run [the chat check](../../../tests/flash_direct_chat.py) with four chats and three turns each. Use 320 rows after the throughput suite, repeat after the long retrieval, then use 1,250 rows followed by 320 with a distinct tag per run. A hit here means the previous input except the transient suffix (three tokens for the fork, two for stock). [Chat measurements](chats.csv) include the intermediate build for diagnosis. Only the first chat group was run on stock.

## Method and data

Use the first 39 batches of the [short replay](../compare_tp2.py) on an idle server. Three warm-up batches are excluded. All 84 measured request bodies per profile matched by SHA-256, and engine token deltas matched response usage. Each combination has three trials. Decode divides generated tokens after the first token of each stream by elapsed time from the first delta to the last close, pooled across trials. Effective prefill divides uncached input by time to the last stream's first delta, pooled across trials. TTFT is the median of each batch's median client latency, including queueing. The 4K and 16K retrieval requests had zero cache hits.

Coding uses temperature 0.7 with reasoning off. Prose uses temperature 1 with high reasoning. Both allow 400 tokens. Prose can consume this budget in reasoning alone. These two columns measure throughput, without scoring generated programs or prose. One four-way coding batch stopped early on one stream. Actual token counts are included in the rates.

[Summary](summary.csv) · [Batches](batches.csv) · [Requests](requests.csv)
