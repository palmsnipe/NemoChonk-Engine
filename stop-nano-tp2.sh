#!/usr/bin/env bash
# Stop the NemoChonk-Nano-95B TP=2 cluster (HEAD_HOST + WORKER1).
#
# Usage:
#   ./stop-nano-tp2.sh                  Stop HTTP server + rank 0..1 containers
#   STOP_NFS=1 ./stop-nano-tp2.sh       Also stop & remove the head NFS-Ganesha sidecar and worker pin containers
#   CLEAN_VOLUMES=1 ./stop-nano-tp2.sh  Also remove worker Docker NFS volumes (implies STOP_NFS=1)
#   ./stop-nano-tp2.sh -h|--help        Show this help
set -euo pipefail

case "${1:-}" in
  -h|--help|help)
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 0
    ;;
esac

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
export NANO_TP2=1
exec "${ROOT}/stop-flash-tp4.sh" "$@"
