#!/usr/bin/env bash
# Launch NemoChonk-Flash-422B-A24B-Preview FITQ 2.0 (3.5 bpw) at TP=2 on spark5 + spark6.
# Weights are exported read-only over ConnectX-7 NFSv4.2 from spark5 (:2053) to spark6.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
export FITQ="${FITQ:-1}"
export TP="${TP:-2}"
export NC_KV_POOL_PAGES="${NC_KV_POOL_PAGES:-6400}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-1048576}"
export NC_SPARK_MEM_RESERVE_GIB="${NC_SPARK_MEM_RESERVE_GIB:-5}"
export MAX_BATCH="${MAX_BATCH:-16384}"
export HTTP_WORKERS="${HTTP_WORKERS:-2}"
# PCA lookup happens in start-flash-tp4.sh after MODEL_DIR is known.
# Do not pin PCA_SIDECAR to the Preview path here: a Derisked FITQ stand
# bind-mounts its own model dir, so a Preview-only path is invisible in /model.
exec "${ROOT}/start-flash-tp4.sh" "$@"
