#!/usr/bin/env bash
# Stop the NemoChonk-Flash-422B TP=4 cluster across spark5..spark8.
#
# Usage:
#   ./stop-flash-tp4.sh                  Stop HTTP server + rank 0..3 containers
#   STOP_NFS=1 ./stop-flash-tp4.sh       Also stop & remove spark5's NFS-Ganesha sidecar and worker pin containers
#   CLEAN_VOLUMES=1 ./stop-flash-tp4.sh  Also remove worker Docker NFS volumes (implies STOP_NFS=1)
#   ./stop-flash-tp4.sh -h|--help        Show this help
set -euo pipefail

case "${1:-}" in
  -h|--help|help)
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 0
    ;;
esac

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
# shellcheck source=scripts/tp4_config.sh
source "${ROOT}/scripts/tp4_config.sh"
# shellcheck source=scripts/tp4_cluster.sh
source "${ROOT}/scripts/tp4_cluster.sh"

mkdir -p "${RUN_DIR}"
if [[ "${NC_HOLDING_LOCK:-0}" != "1" ]]; then
  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    die "Another start/stop is already in progress (lock: ${LOCK_FILE})."
  fi
fi

# 1. Stop OpenAI HTTP server on spark5
if command -v systemctl >/dev/null 2>&1 && [[ "$(systemctl --user is-system-running 2>/dev/null || true)" =~ ^(running|degraded)$ ]]; then
  systemctl --user stop "${HTTP_UNIT_NAME}" 2>/dev/null || true
  systemctl --user reset-failed "${HTTP_UNIT_NAME}" 2>/dev/null || true
fi

if [[ -f "${RUN_DIR}/http.pid" ]]; then
  pid="$(tr -d '[:space:]' < "${RUN_DIR}/http.pid")"
  if [[ "${pid}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${pid}" 2>/dev/null; then
    log "Stopping HTTP server (PID ${pid})..."
    kill "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 1
    done
    kill -0 "${pid}" 2>/dev/null && kill -9 "${pid}" 2>/dev/null || true
  fi
  rm -f "${RUN_DIR}/http.pid"
fi

# 2. Archive container logs if any rank container exists, then remove containers on spark5..spark8
has_any=0
docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1 && has_any=1
if (( has_any == 1 )) && [[ "${ARCHIVE_ON_STOP:-1}" == "1" ]]; then
  ts="$(date -u +%Y%m%dT%H%M%SZ)-$$"
  dest="${LOG_ARCHIVE_DIR}/stop-${ts}"
  tp4_collect_logs "${dest}" || true
  ln -sfn "${dest}" "${LOG_ARCHIVE_DIR}/latest"
  log "Archived cluster logs to ${dest}"
fi

if docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  log "Stopping rank 0 container ${CONTAINER_NAME} on $(hostname)..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

for i in $(all_worker_ids); do
  host="$(whost "${i}")"
  if wssh_n "${i}" docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    log "Stopping rank ${i} container ${CONTAINER_NAME} on ${host}..."
    wssh_n "${i}" docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  fi
done

rm -f "${SOCK_PATH}"

# 3. Optional NFS sidecar & worker volume cleanup
stop_nfs="${STOP_NFS:-0}"
clean_vols="${CLEAN_VOLUMES:-0}"
[[ "${clean_vols}" == "1" ]] && stop_nfs=1

if [[ "${stop_nfs}" == "1" ]]; then
  for i in $(all_worker_ids); do
    host="$(whost "${i}")"
    pin="${NFS_MODEL_VOLUME}-pin"
    if wssh_n "${i}" docker container inspect "${pin}" >/dev/null 2>&1; then
      log "Removing NFS pin container ${pin} on ${host}..."
      wssh_n "${i}" docker rm -f "${pin}" >/dev/null 2>&1 || true
    fi
    if [[ "${clean_vols}" == "1" ]] && wssh_n "${i}" docker volume inspect "${NFS_MODEL_VOLUME}" >/dev/null 2>&1; then
      log "Removing NFS Docker volume ${NFS_MODEL_VOLUME} on ${host}..."
      wssh_n "${i}" docker volume rm "${NFS_MODEL_VOLUME}" >/dev/null 2>&1 || warn "Could not remove volume ${NFS_MODEL_VOLUME} on ${host}"
    fi
  done

  if docker container inspect "${NFS_DOCKER_CONTAINER}" >/dev/null 2>&1; then
    log "Removing NFS-Ganesha sidecar container ${NFS_DOCKER_CONTAINER} on $(hostname)..."
    docker rm -f "${NFS_DOCKER_CONTAINER}" >/dev/null 2>&1 || true
  fi
fi

log "Stopped."
