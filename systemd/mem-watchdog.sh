#!/usr/bin/env bash
# mem-watchdog.sh — host memory protection for the Qwen4 SGLang container.
#
# Kills the production container when MemAvailable stays below the threshold
# (default 3072 MiB) for 3 consecutive 1s checks. On unified LPDDR5X the LLM
# container is by far the largest consumer; killing it deterministically is
# better than letting the kernel OOM-killer pick arbitrary victims.
#
# After a kill the container is left STOPPED (restart: unless-stopped does not
# auto-restart a docker-killed container — deliberate, so it stays down while
# the host is under pressure). Recover with:
#   systemctl --user restart qwen4-35b-a3b
#   (or: cd ~/qwen4-spark && docker compose up -d)
#
# Env overrides:
#   WATCHDOG_CONTAINER      (default qwen4-35b-a3b-sglang)
#   WATCHDOG_THRESHOLD_MIB  (default 3072)
#   WATCHDOG_INTERVAL       (default 1 second)
#   WATCHDOG_DRY_RUN=1      log the would-kill decision instead of killing
set -u
CONTAINER="${WATCHDOG_CONTAINER:-qwen4-35b-a3b-sglang}"
THRESHOLD_MIB="${WATCHDOG_THRESHOLD_MIB:-3072}"
INTERVAL="${WATCHDOG_INTERVAL:-1}"
DRY_RUN="${WATCHDOG_DRY_RUN:-0}"

log() { echo "[mem-watchdog] $(date '+%F %T') $*"; }

# Self-check: is docker reachable from this context (user manager groups)?
if ! docker info >/dev/null 2>&1; then
  log "ERROR: docker not reachable — watchdog idle, retrying in 60s"
  sleep 60
  exit 1
fi

low_streak=0
log "watching '$CONTAINER': kill if MemAvailable < ${THRESHOLD_MIB} MiB for 3 consecutive checks (dry_run=${DRY_RUN})"

while true; do
  avail_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
  running=$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo false)

  if [ "${avail_mib:-999999}" -lt "$THRESHOLD_MIB" ] && [ "$running" = "true" ]; then
    low_streak=$((low_streak + 1))
    log "WARN: MemAvailable=${avail_mib} MiB < ${THRESHOLD_MIB} MiB (${low_streak}/3)"
    if [ "$low_streak" -ge 3 ]; then
      if [ "$DRY_RUN" = "1" ]; then
        log "DRY-RUN: would docker kill '$CONTAINER' now (not killing)"
      else
        log "KILL: docker kill '$CONTAINER' (MemAvailable=${avail_mib} MiB)"
        if docker kill "$CONTAINER"; then
          log "killed — container left stopped; recover: systemctl --user restart qwen4-35b-a3b"
        fi
      fi
      low_streak=0
      [ "$DRY_RUN" = "1" ] || sleep 30   # cooldown while host recovers
    fi
  else
    if [ "$low_streak" -ne 0 ]; then
      log "MemAvailable recovered (${avail_mib} MiB) — streak reset"
    fi
    low_streak=0
  fi
  sleep "$INTERVAL"
done
