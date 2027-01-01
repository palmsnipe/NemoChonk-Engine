#!/usr/bin/env bash
# Launch NemoChonk-Flash-422B-A24B-Preview FITQ 2.0 (3.5 bpw) at TP=4 on spark5..spark8.
# Weights (~170 GiB total, ~46 GiB/rank) are exported read-only over ConnectX-7 NFSv4.2
# from spark5 (:2053) to spark6, spark7, and spark8.
# Defaults: FP8 KV+Idx cache, 1M context, 5.96M pooled KV tokens (23296 pages), 16 concurrent slots.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
export FITQ="${FITQ:-1}"
export TP="${TP:-4}"
export MEM_NEED_GIB="${MEM_NEED_GIB:-92}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-1048576}"
export MAX_SLOTS="${MAX_SLOTS:-16}"
export HTTP_WORKERS="${HTTP_WORKERS:-2}"
# MAX_BATCH and NC_KV_POOL_PAGES come from env > scripts/local.sh > scripts/tp4_config.sh defaults.
export NC_SPARK_MEM_RESERVE_GIB="${NC_SPARK_MEM_RESERVE_GIB:-7}"
export NC_FITQ2_TP2_VISION_RANK1="${NC_FITQ2_TP2_VISION_RANK1:-1}"
exec "${ROOT}/start-flash-tp4.sh" "$@"
