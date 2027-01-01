# Changelog

## tp2-v0.4.0 — 2026-12-29

- Integrated [rolliejg’s eight-head FP8 decode scorer](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/60) and parallelized exact rank selection. Both ranks receive the grid multiplier. Eligible batches use wide scoring by default.
- Updated Flash TP2 direct answers for OpenAI chat and Anthropic Messages. A newline between thinking markers reduces visible planning. Text-only paged requests can reuse the prefix before all three tokens. Older engines retain the two-marker path.
- Added [matched coding and retrieval benchmarks](benchmarks/flash-tp2/pr60/direct/), direct-answer checks, and coverage of cache boundaries. Four cached 128K streams averaged 112.03 tok/s over five sampled batches.
- Kept the guarded 4M profile opt-in. The model weights, slot count, vision placement, spark-attic allocation and memory guards are unchanged. Rebuild both ranks and update the HTTP server together.

## tp2-v0.3.0 — 2026-12-29

- Added optional temporary KV mirroring and distributed sparse index scoring for long prefills on two Sparks. The layer owner still commits new KV pages.
- Added a compact scratch layout for 12,288-row prefill batches with the 4M pool. The launcher rejects that batch size without compact scratch. The startup checks, memory reserve and watchdog requirements are unchanged.
- Added optional short final prefill rounds for similar long prompts and paired attention for short single-lane verification and drafting graphs. All new switches default to off. See the [configuration guide](KV-SHARDING.md#experimental-prefill-options).
- Extended the [benchmark runner](benchmarks/flash-tp2/replay.py) with long retrieval, single-stream and repeated concurrent workloads. Published [prefill measurements](benchmarks/flash-tp2/v0.3.0/) and [decode results across restarts](benchmarks/flash-tp2/v0.3.0/concurrent/). The three tested scheduler overrides remain unset.

## tp2-v0.2.0 — 2026-12-28

This release integrates six changes from [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) into the Flash TP2 fork.

- MiaDash Agent preserved supplied reasoning across user turns ([#42](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/42)) and ordered prefill token uploads on the main CUDA stream ([#43](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/43)). Set `NC_DROP_OLD_REASONING=1` to drop older reasoning as before.
- GarrettFaucher restored GPU drafting when a reply resumes from a generation checkpoint ([#47](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/47)).
- Alexbob0 fixed five-row K=4 verification coverage and hardened expert selection against NaNs ([#51](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/51)).
- csillag bounded KV reservations at the context limit ([#54](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/54)) and isolated KV allocation failures to the affected request ([#55](https://github.com/MiaAI-Lab/NemoChonk-Engine/pull/55)). The completions endpoint now returns an error for failed generations.
- [Two-Spark benchmarks](benchmarks/flash-tp2/v0.2.0/) show improved tool-history reuse and faster resumed decode. Long greedy outputs can vary between cache paths. The 4M profile remains opt-in.

## tp2-v0.1.0 — Flash on two DGX Sparks

First release of the palmsnipe fork, based on [MiaAI-Lab’s engine at 8300e53](https://github.com/MiaAI-Lab/NemoChonk-Engine/commit/8300e537c9aa4bb173a377a2aa1d9ed9573b34b1).

- Added opt-in 3M and 4M shared KV profiles with layer sharding, spark-attic and vision on the worker.
- Restored direct-answer prefix reuse. Profile B overlaps query transfers and batches short direct-answer prompts. Paired verification remains experimental and off by default.
- Fixed silent code responses after a stray tool-call marker in the OpenAI and Anthropic chat frontends.
- Added [configuration and guard requirements](KV-SHARDING.md) and [two-Spark benchmarks and validation](benchmarks/flash-tp2/). Standard launcher defaults are unchanged.

## v1.1 — 2026-12-30

### Changed
- **NemoChonk-Nano decode optimizations (10-round loop, `TV = 0`, strict MXFP8 default):**
  - Rebuilt decode MoE W1 (`moe_w1_n768_2np_k`, `w1_pair_pref=1`, `w1_npw=2`, `w1_grid_y=24`, `w1_sc2=1`) and W2 (`lean128`, `w2_sc4=1`, SMEM-staged `w2_sx=1`) with lower register usage and 0 spills.
  - Added lossless Stage B `SbTileK128` MXFP8 (`mx8_sb=1`, `sb_sc4=1`, lane-packed `sb_exc4=1`), lossless 12-bit BF16 SoA + fused dual `gate+down` (`bf16_p12=2`, `p12_up=1`, `−28` graph launches), sparse `dense_w2` (`T<=4`), fused `clamped_relu2`, and `shared_t32_ta=1` (`drv=56 → 0`).
  - Enabled CUDA Graph `UseNodePriority` (`graph_node_prio=1`) with row-threshold W1 priority (`w1_prio_r_thr=15`), plus OLS allocator recalibration and `allow_k0=0` / `nano_copy_min_len=6`.
  - Added covariance-weighted PCA-256 draft sidecar support (`nc_pca256_cov_r3.bin`, `pca_swz_xgrp=1`), per-concurrency entropy-gated speculative depth `K ∈ {1,2,3}` (`conf_gate_mode=2`, `conf_per_b=1`, zero-sync `K=1` at `B>=7`), and `NC_TUNE_FILE` hot-reload tuning.
- **NemoChonk-Nano prefill optimizations (`cached=0`, `4k–256k`):**
  - Raised default chunking to `MAX_BATCH=16384` with `pf_tail_absorb=2048` and `8K`/`16K` cuBLASLt MXFP8 buckets.
  - Upgraded QMMA prefill MoE (`w2_qmma_ctg=1`, `w2_qmma_bn=128`, `w1_2x4=1`, `moe_w1_ind_a=1`, parallel `moe_pf_fast_glue=1`, `TRANS_SC` + all-bk-live `moe_pf_r10_fast=1`).
  - Upgraded GDP prefill (`gdp_tf32=1`, `gdp_scan_2vt=1`, `gdp_scan_pipe=1`, `gdp_inv3=1`, `gdp_trim_tri=1`), deferred mixer wide-residual writes (`wide_defer=1`), and sparse MQA / DSA (`NC_SMQA_H16_V2=2` default, `dsa_dense_fast=1`, `dsa_r9_fast=1`).
- **Updated `sparkDash` live benchmarks (`ctx=524288`, `slots=8`, `T=1.0`, thinking on):**
  - Decode agg median **`+12.62%`** (`×1: 76.4`, `×2: 127.4`, `×4: 204.8`, `×8: 307.3 tok/s`).
  - Prefill throughput median **`+47.37%`** (`4k: 5,334.4`, `8k: 5,650.2`, `16k: 5,420.3`, `32k: 5,295.7`, `64k: 5,175.6`, `128k: 5,057.1`, `256k: 4,852.5 tok/s`).

### Fixed
- Fixed `s_inv_z` normalization race across all 4 draft finalize kernels, `draft_temp_scale` bypass sites, Stage B `slice_linear_rows` offsets and `ckey` isolation (`mx8_sb`, `sb_exc4`), `thinking_budget` early-break `last_slot`, paged-KV promotion cap (`Suite 70A`), W1 graph-priority kernel name matching, `pf_shared_ms` profiling timer, and Suite `70C` deterministic W2 oracle.
- Verified with `make test-host` (`4/4`) and `./build/test_kernels` (incl. Suites `62–70I`, `0 failures`, `0` register spills on new kernels).
- **Tool-call text is no longer read as control tokens:** streamed tool-call arguments keep a literal `</s>` (it was deleted, so streamed and whole replies differed), legacy JSON calls whose arguments mention `[ARGS]` or `[THINK]` parse, and streamed calls and calls recovered from unclosed reasoning split only at the real `[ARGS]` / `[CALL_ID]` tokens, as `split_reply` does. `[ARGS]` typed out after a `[TOOL_CALLS]` token no longer starts a call. Control tokens that mark nothing are dropped from content, reasoning and arguments instead of being written out as text.

## Unreleased — NemoChonk-Nano TP=2 on 2× DGX Spark

### Added
- **Nano-95B TP=2 (`start-nano-tp2.sh` / `stop-nano-tp2.sh`):** runs one `NemoChonk-Nano-95B-A7B-Preview` instance across two DGX Sparks (`HEAD_HOST` rank 0 + `WORKER1` rank 1) over the existing ConnectX-7 RDMA/NCCL + NFSv4.2 transport. Default capacity: **1M ctx**, **16 slots** (up to 32), **40,960 KV pages = 10.49M pooled tokens = 58.01 GiB/rank** (shared paged FP8 KV+Idx pool, replicated because `attn_n_kv_heads=1`), `MAX_BATCH=16384`, Vision on rank 1, PCA-256 sidecar sharded `131,072` rows/rank.
- **Nano TP profile in engine init:** enables TP transport + generic fast paths for Nano (`enable_sharded_lm_head`, `enable_dist_stoch_verify_`, `enable_coalesced_moe_ar`, `enable_fused_ar_wide`, `enable_sharded_moe_pre_/up_`, `enable_sharded_mtp_linear_`) while keeping Flash-only CUDA graph emitters, TC prefill and Track B defaults off. Flash TP=2/4 and Nano TP=1 gating is unchanged.
- **Weight loader:** `shard_lm_head` now also applies to `cfg.is_nano() && tp > 1` (vocab/2 = 131,072 rows/rank; PCA sidecar and MXFP4 draft head split per rank).
- **GDP prefill for 12 local heads:** instantiated the existing fused conv+WY prep/scan templates (`gdp_wy_prep_chunk16_fused_conv_v2_opt_kernel<12>`, `gdp_wy_scan_chunk16_8w_kernel<1,12>`) for Nano TP=2 instead of the slow unfused conv+Householder fallback (GDP prefill 1233 → 462 ms per 8K chunk).
- **TP=2 sequence-parallel DSA indexer for Nano:** enabled the existing `build_dsa_sp_plan_tp2` + packed all-gather path for MXFP8 Nano TP=2 (long-context prefill → ~5.2K tok/s at 126K prompt).
- **KV pool TP-safe sizing:** page capacity is exchanged across ranks via all-gather and clamped to the minimum budget-derived fit (ranks differ by Vision placement); over-sized `NC_KV_POOL_PAGES` logs a warning and clamps instead of OOMing one rank.
- **Parity/benchmark helper:** `tests/nano_tp2_check.py` (greedy output parity vs a saved TP=1 strict Track-A reference + C=1..16 decode benchmark).
- **Launcher/config isolation:** `scripts/tp4_config.sh` gains a `NANO_TP2=1` family with its own state/run/log/socket/NFS names & ports (NFS 2054, export 154), `NC_USE_SYSTEMD=0` default for Nano (setsid + pidfiles), and parameterized `NC_TAG`/`HTTP_UNIT_NAME` so Flash and Nano stacks do not collide. `scripts/start.sh` also honors `NC_USE_SYSTEMD=0`.

### Verified
- Strict Track A greedy outputs of Nano TP=2 match single-GPU Nano TP=1 **exactly** on 6 prompts (math/code/Catalan/needle), plus prefix-cache reuse, 8-way concurrent shared-prefix COW, 126K & 858K-token needle recall and remote Vision (`Vermell` on a red image).
- Memory on each Spark: ~91–93 GiB resident (incl. 3.0 GiB BF16 shadows), ~19–20 GiB `MemAvailable` with 40,960 KV pages; `MAX_BATCH=16384` + Track A prefill ~5.5K tok/s at 52K prompt. Track B (`MX8=15`/`QMMA=1`) was tested on TP=2 and is slower (~4.9K tok/s) than strict Track A with the TP=2 geometry, so it stays opt-in.

## v1.04 — 2026-12-26

### Added
- **Anthropic-compatible `/v1/messages` endpoint (#15):** supports `system` (string or text blocks), `messages` (`text`, `image`, `thinking`, `tool_use`, `tool_result` incl. images), `tools` (`input_schema`), `tool_choice` (`auto`/`any`/`none`/`tool` + `disable_parallel_tool_use`), `thinking` (`enabled` with `budget_tokens` or `disabled`), `stop_sequences`, and both JSON and Anthropic SSE streaming (`message_start`, `content_block_start`, `content_block_delta` with `thinking_delta`/`text_delta`/`input_json_delta`, `content_block_stop`, `message_delta`, `message_stop`, `ping`, `error`). Reports `stop_reason` (`end_turn`, `tool_use`, `max_tokens`, `stop_sequence`) and `usage` (`input_tokens`, `output_tokens`, `cache_read_input_tokens`). Host tests in `tests/test_anthropic_messages.py`.
- **Direct answers & prefix caching (#16, #32, #33, #35):** requests with `reasoning_effort: "none"`, `chat_template_kwargs.enable_thinking: false`, `chat_template_kwargs.thinking: false`, `chat_template_kwargs.thinking_mode` (`"off"`/`"none"`/`"disabled"`/`"chat"`), top-level `enable_thinking: false` / `thinking: false`, or `thinking: {"type": "disabled"}` encode Tekken `low` and prefill `[THINK][/THINK]` (`[34, 35]`). Paged KV snapshots the exact hybrid state right before those transient markers (`cache_before_suffix=2`, `NC_DIRECT_PREFIX_CACHE=1` default) so follow-up turns reuse the chat prefix, reconciled cleanly with `[INST]` turn-boundary checkpoints (#29).
- **OpenAI `stop` sequences & HTTP compatibility (#18, #28, #35):** supports string/list `stop` on `/v1/chat/completions` (JSON and streaming SSE with partial-prefix tail buffer across token boundaries and keepalives), `--max-output-tokens` CLI flag & `NC_MAX_OUTPUT_TOKENS` alias, `NC_DEFAULT_REASONING_EFFORT`, `NC_IPC_TIMEOUT` forwarding in `scripts/start.sh`, strict `max_tokens`/`max_completion_tokens` validation (rejecting booleans/0/negative/floats/overflow), non-empty `messages` check, and `code: "context_length_exceeded"` on over-long prompts (chat and `/v1/completions`).
- **Dual MXFP8 prefill + MXFP4 decode trunk weights (#17):** `TRUNK_QUANT=mxfp4` now retains MXFP8 main weights for Track B prefill while building optional MXFP4 decode copies for `M<=32` rows (opt-in; default stays `TRUNK_QUANT=mxfp8`).
- **Longer copy drafts (#22):** with one decoding session, a 12-token suffix match following a fully accepted copy now drafts 7 tokens instead of 3 (`NC_LONG_COPY=7`; `0` restores 3). Recurrent rollback buffers grow to 8 speculative rows (~26 MiB/slot). Long-context DSA scorer runs per 4 rows of a lane so 8-row steps stay on Tensor Cores. Includes `tests/test_copy_draft.cpp` and GPU parity tests.
- **Thinking budget (#19, #24):** a request's `thinking_budget` (or `NC_THINKING_BUDGET`) caps reasoning inside `[THINK]...[/THINK]`. At the cap the engine inserts `[/THINK]` directly in a single request (`include/nc_think_budget.h`, `src/engine.cu`), eliminating double-prefill of reasoning and removing `cached_tokens` clamping to prompt length. Usage reports `completion_tokens_details.reasoning_tokens`.
- **Continuing an assistant reply (#23):** `continue_final_message: true` (or `add_generation_prompt: false`) continues a final assistant message without an end-of-turn marker, preserving leading `<think>` reasoning (closed or open).
- **Host test target (`Makefile`, #29):** added `make test-host` running `test_tool_choice`, `test_prefill_chunk`, `test_copy_draft`, and `test_think_budget` without a GPU; `make test` runs `test-host` before `test_kernels`.

### Changed
- **Fused small-batch MoE router, dedup & W2 conversion (#13):** fuses warp-per-token top-10 sigmoid+bias selection with block dedup (`T=2..8`, `E<=512`), replaces serial 512-expert dedup scan with a 2-level parallel prefix scan, and fuses final `f32 -> bf16` conversion into `moe_w2_kmajor_sparse_dedup_kernel`. Bitwise identical (`bit_diffs=0`, `max_err=0`).
- **Batched column loads in wide-residual norm kernel (#27):** `wide_write_dual_read_rmsnorm_kernel` issues 6-column loads together for `num_streams == 3`. Output bits are unchanged.

### Fixed
- **Prefix cache checkpoints at Tekken `[INST]` boundaries (#29):** single-slot paged prefill now checkpoints right after the last `[INST]` (token ID `3`) while preserving penultimate page-aligned checkpoints and bounding LRU entries per prompt (`include/nc_prefill_chunk.h`).
- **MTP cache catch-up before generation checkpoints (#21):** includes stopped lanes in batched MTP KV catch-up before `finish_session` saves the checkpoint, preventing GPU drafting from disabling on restored follow-ups and retries (`tests/mtp_restore.py`).
- **GB10 cold-load `mmap` stall (#34):** calls `madvise(..., MADV_POPULATE_READ)` (guarded with `#ifdef MADV_POPULATE_READ`) in `SafetensorsArchive::open_dir()` to prevent slow first-touch DMA faults during weight loading.
- **FD reuse hang in `AsyncIpcWriter` (#24, #26):** erases the fd map entry before `close()` (only if it still references the same connection) and ignores stale epoll events on closed connections.
- **Unreadable image silently dropped (#24):** engine now replies with an error event instead of shifting subsequent image embeddings; HTTP server surfaces it as HTTP 500 or SSE `error` event + `[DONE]`.
- **Full-window default output & `finish_reason: "length"` (#14, #18, #19, #20, #31, #35):** requests omitting `max_tokens` now default to the remaining context window (capped by `NC_DEFAULT_MAX_TOKENS` / `NC_MAX_OUTPUT_TOKENS` / `--max-output-tokens` when set), fixing truncation of uncapped reasoning and context-compression summaries. Cutoffs report `"length"` across chat JSON, chat SSE (including partial tool calls), and `/v1/completions`; natural EOS on the final allowed token stays `"stop"`.
- **Abandoned non-streamed requests kept generating (#19):** server polls client socket health and cancels the engine request on disconnect, removing the 600 s idle limit on queued non-streamed requests.
- **Over-long prompts rejected early (#19, #28, #35):** prompts meeting or exceeding `max_seq_len` return HTTP 400 (`context_length_exceeded`) before enqueue.
- **Agent conversation & tool fixes (#20, #23, #25, #30):**
  - Late `system` messages after assistant/tool turns become marked user turns (`[System instruction]`) instead of HTTP 500.
  - Tool results as content parts join text and pass images to vision; user messages accept `input_text` and `null`.
  - Unanswered tool calls receive placeholder results and `tool` messages without `tool_call_id` pair automatically.
  - Tools missing `parameters` get an empty object schema; unknown function fields (e.g. BFCL `response`) are stripped.
  - `reasoning_effort` reads `chat_template_kwargs.reasoning_effort` and `reasoning.effort` after top-level.
  - Replies split on control-token IDs (`split_reply`), preventing phantom tool calls from literal `[TOOL_CALLS]` text or tokens inside `[THINK]`.
  - Failed streams end with an OpenAI-style `error` event and `[DONE]`; early non-streamed disconnects return HTTP 500.
  - Unique `call_<24 hex>` tool call IDs across replies; `content: null` beside tool calls; `parallel_tool_calls: false` keeps the first call; `tool_choice: "none"` keeps tools in prompt and stops at `[TOOL_CALLS]`.
  - Unknown `POST` paths return 404 before body parsing; `null` sampling fields use defaults; random unseeded seeds masked to 32 bits; fallback tokenizer errors when tools are present.
  - Tool-loop reasoning (`reasoning_content` / `reasoning`) is kept after the last user turn (including user reminders after tool results) and dropped from earlier turns.

### Notes
- **Issue #10** (DGX Spark GB10 tuning notes) was already merged (`#7`) and documented in `v1.03` (`771f331`).

## v1.03 — 2026-12-23

### Added
- **Required and named `tool_choice` enforcement (#12):** enforces `"tool_choice": "required"` and named `{"type": "function", "function": {"name": "..."}}` directly in the CUDA sampler (`include/nc_tool_choice.h`, `src/engine.cu`, `src/main.cpp`), pausing speculative decoding and bypassing the fused sampling graph during the constrained `[TOOL_CALLS]... [ARGS]` header. Named requests expose only the selected tool definition to Tekken v15, and the HTTP server validates complete JSON object arguments before returning JSON or buffered SSE (HTTP 502 on invalid/truncated output; HTTP 400 on unsupported options). Includes standalone host tests (`tests/test_tool_choice.cpp`, `tests/test_chat_options.py`).
- **vLLM-style `--served-model-name` alias (#9):** `server/http_server.py` now accepts `--served-model-name` as an alias for `--model-name` and defaults from the `MODEL_NAME` environment variable.
- **Short-context TC split-K decode attention (#8):** enabled `short_ctx_splitk` for the engine's trunk-verify and MTP-draft decode attention paths (`max_valid_pos <= dsa_topk`), reusing the Tensor-Core split-K kernel with an added short-context parity check in `tests/test_kernels.cu` (`rmse = 5.53e-07`).
- **Dual-weight `GDP_QUANT=mxfp4` mode (#11):** keeps MXFP8 GDP main weights for Track B prefill while loading optional MXFP4 decode copies (`wqkv_gate_mx4`, `wo_mx4`) for decode batches up to `R=32` rows via templated `gemv_mxfp4_tc_kernel<M_TILES, ...>` (`M_TILES=1/2`). Default remains `GDP_QUANT=mxfp8`.
- **Track B prefill default on DGX/RTX Spark (#7):** `scripts/start.sh` defaults to `NC_DENSE_PREFILL_MX8=15` and `NC_MOE_PREFILL_QMMA=1` on compute capability `12.1` (engine/CLI defaults stay strict Track A).

### Fixed
- **Forward `MODEL_NAME` to HTTP server (#9):** `scripts/start.sh` now passes `--model-name "${MODEL_NAME}"` in `HTTP_ARGS` so custom model names apply to `/v1/models`, responses, and `/metrics`.
- **Reject unsupported `tool_choice` / `response_format` (#6):** returns HTTP 400 for `tool_choice: "none"` and unsupported `response_format` types instead of silently ignoring them.
- **Skip empty assistant messages in Tekken history (#4):** prevents HTTP 500 from `mistral_common` validation when a prior assistant message has empty content and no `tool_calls`.
- **Docker wrapper & security hardening (#3, #5):** added `docker/` wrapper (runs non-root by default with isolated `/dev/shm` and `mistral-common[opencv]`).

### Documentation
- Documented `MODEL_NAME` / `--served-model-name` (#9), `GDP_QUANT=mxfp4` dual-weight behavior (#11), forced tool-choice usage & host tests (#12), and community DGX Spark GB10 tuning notes (`NC_DRAFT_TEMP_SCALE=0.80` option and `~79–83s` cold restart with `NC_KV_POOL_PAGES=8192`) (#10).

## v1.02 — 2026-12-22

### Fixed
- **Multimodal OpenCV dependency (#2):** updated `scripts/setup_wsl.sh` to install `mistral-common[opencv]` (and `opencv-python-headless`) and verify `import cv2`, preventing `500 ImportError: opencv is not installed` on image requests through the official Tekken v15 tokenizer path. Added a startup warning in `scripts/start.sh` if `mistral_common` is present without `cv2`.
- **`python3-numpy` / Quick Start docs (#1):** documented `./scripts/setup_wsl.sh` (works on DGX Spark Linux as well as WSL2), `python3-numpy` requirement, `.venv/bin/python`, and `--rank 256` for `scripts/build_pca_head.py` in `README.md`.

## v1.01 — 2026-12-22

### Fixed
- **Incremental OpenAI SSE `delta.tool_calls` streaming** (`server/http_server.py`): added `_ToolCallStreamer` to stream Mistral Tekken v15 `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>` chunks in real time instead of buffering entire multi-file tool-call batches until `done`. Prevents client idle-stream timeouts (e.g., 120s `StreamIdle`) during long tool calls and flushes preceding content text immediately on `[TOOL_CALLS]`.
- Handles split `[ARGS]`, `[CALL_ID]`, and `</s>` tokens across token boundaries, falls back cleanly to legacy JSON parsing when `[ARGS]` is absent, and exits cleanly on client disconnects.
- **Launcher & security polish:** kept keyless `0.0.0.0:8888` as default with opt-in `API_KEY` Bearer auth on `/v1/*` and opt-in `NC_ALLOW_LOCAL_IMAGES=1`; added request-body/image size caps, `dict` validation, monotonic smoke-test timing, `LD_LIBRARY_PATH` trailing-colon fix, `SKIP_PCA=1` handling, `NC_DSA_DENSE_BQ4`/`NC_STREAM_PRIO` forwarding, strict PID validation in `scripts/stop.sh`, and `.gitattributes` (CRLF for `*.bat`, LF for `*.sh`/source).

## v1.00 — 2026-12-22

- Initial release of **NemoChonk Nano for DGX & RTX Spark** (`nemochonk-engine`, SM120/SM121 C++17/C11/CUDA 13 engine by MiaAI-Lab).
- Added Linux launcher stack (`start.sh`, `scripts/config.sh`, `scripts/banner.sh`, `DRY_RUN=1`, `flock` lock, log archiving, `/metrics` status summary, startup smoke test, 5s animated truecolor chonk-cat banner).
- Added Windows **RTX Spark** end-to-end launcher (`start.bat` + `scripts/setup_wsl.sh`) targeting WSL2 (Ubuntu).
- Added **Apache License 2.0** (`LICENSE`), credits, hero GIF, and verified sparkDash decode/prefill benchmarks (`512k` context × `8` concurrent slots, `17m 10s` measured restart, `86.79 GiB` resident).
