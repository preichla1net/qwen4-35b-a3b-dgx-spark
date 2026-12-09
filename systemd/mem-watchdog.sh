#!/usr/bin/env bash
# mem-watchdog.sh — host memory + server-health protection for the Qwen4 SGLang container.
#
# TWO guards:
# 1. MEMORY: kill the container when MemAvailable stays below the threshold
#    (default 3072 MiB) for 3 consecutive 1s checks. On unified LPDDR5X the LLM
#    container is by far the largest consumer; killing it deterministically is
#    better than letting the kernel OOM-killer pick arbitrary victims.
#    After a memory kill the container is left STOPPED (restart: unless-stopped
#    does not auto-restart a docker-killed container — deliberate, so it stays
#    down while the host is under pressure). Recover with:
#      systemctl --user restart qwen4-35b-a3b
#
# 2. HEALTH: restart the container when its /health endpoint fails
#    HEALTH_FAILS consecutive probes (default 6, every HEALTH_EVERY=5s ≈ 30-60s
#    of real failure). Two safety rails:
#      - GRACE: never touch a container with uptime < GRACE_S (default 600s) —
#        model load takes ~300s warm, and we must never fight a legitimate
#        startup/restart. Failures during grace reset the streak.
#      - CAP: at most RESTART_CAP (default 3) restarts per RESTART_WINDOW_S
#        (default 1800s). On cap exhaustion: GIVE-UP (log loudly, skip the health
#        guard until the window expires, then retry) — a fundamentally broken
#        server must not be restart-looped forever. HUMAN INTERVENTION hint.
#
# Env overrides:
#   WATCHDOG_CONTAINER        (default qwen4-35b-a3b-sglang)
#   WATCHDOG_THRESHOLD_MIB    (default 3072)
#   WATCHDOG_INTERVAL         (default 1s main tick)
#   WATCHDOG_DRY_RUN=1        log would-act decisions instead of acting
#   WATCHDOG_HEALTH=0         disable the health guard (memory guard only)
#   WATCHDOG_HEALTH_URL       (default http://127.0.0.1:8000/health)
#   WATCHDOG_HEALTH_EVERY     (default 5s probe cadence)
#   WATCHDOG_HEALTH_FAILS     (default 6 consecutive failures)
#   WATCHDOG_GRACE_S          (default 600s uptime grace)
#   WATCHDOG_RESTART_CAP      (default 3 per window)
#   WATCHDOG_RESTART_WINDOW_S (default 1800)
set -u
CONTAINER="${WATCHDOG_CONTAINER:-qwen4-35b-a3b-sglang}"
THRESHOLD_MIB="${WATCHDOG_THRESHOLD_MIB:-3072}"
INTERVAL="${WATCHDOG_INTERVAL:-1}"
DRY_RUN="${WATCHDOG_DRY_RUN:-0}"
HEALTH_ENABLED="${WATCHDOG_HEALTH:-1}"
HEALTH_URL="${WATCHDOG_HEALTH_URL:-http://127.0.0.1:8000/health}"
HEALTH_EVERY="${WATCHDOG_HEALTH_EVERY:-5}"
HEALTH_FAILS="${WATCHDOG_HEALTH_FAILS:-6}"
GRACE_S="${WATCHDOG_GRACE_S:-600}"
RESTART_CAP="${WATCHDOG_RESTART_CAP:-3}"
RESTART_WINDOW_S="${WATCHDOG_RESTART_WINDOW_S:-1800}"

log() { echo "[mem-watchdog] $(date '+%F %T') $*"; }

# Self-check: is docker reachable from this context (user manager groups)?
if ! docker info >/dev/null 2>&1; then
  log "ERROR: docker not reachable — watchdog idle, retrying in 60s"
  sleep 60
  exit 1
fi

mem_streak=0
health_streak=0
last_health_check=0
giveup_until=0
restart_times=()

# Seconds the container has been running; fails (non-zero return) if not running.
container_uptime_s() {
  local started running started_epoch now_epoch
  started=$(docker inspect -f '{{.State.StartedAt}}' "$CONTAINER" 2>/dev/null) || return 1
  running=$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null) || return 1
  [ "$running" = "true" ] || return 1
  started_epoch=$(date -d "$started" +%s 2>/dev/null) || return 1
  now_epoch=$(date +%s)
  echo $((now_epoch - started_epoch))
}

# Drop restart timestamps older than the window (bash-5 safe under set -u).
prune_restart_window() {
  local now cutoff t kept=()
  now=$(date +%s)
  cutoff=$((now - RESTART_WINDOW_S))
  for t in "${restart_times[@]:-}"; do
    [ -n "$t" ] && [ "$t" -ge "$cutoff" ] && kept+=("$t")
  done
  if [ ${#kept[@]} -eq 0 ]; then restart_times=(); else restart_times=("${kept[@]}"); fi
}

log "guards: memory-kill (<${THRESHOLD_MIB} MiB x3) + health-restart (${HEALTH_FAILS} failed probes every ${HEALTH_EVERY}s, grace ${GRACE_S}s, cap ${RESTART_CAP}/${RESTART_WINDOW_S}s) on '$CONTAINER' (dry_run=${DRY_RUN}, health=${HEALTH_ENABLED})"

while true; do
  now=$(date +%s)
  running=$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo false)

  # ---------- guard 1: memory ----------
  avail_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
  if [ "${avail_mib:-999999}" -lt "$THRESHOLD_MIB" ] && [ "$running" = "true" ]; then
    mem_streak=$((mem_streak + 1))
    log "WARN: MemAvailable=${avail_mib} MiB < ${THRESHOLD_MIB} MiB (${mem_streak}/3)"
    if [ "$mem_streak" -ge 3 ]; then
      if [ "$DRY_RUN" = "1" ]; then
        log "DRY-RUN: would docker kill '$CONTAINER' now (not killing)"
      else
        log "KILL: docker kill '$CONTAINER' (MemAvailable=${avail_mib} MiB)"
        if docker kill "$CONTAINER"; then
          log "killed — container left stopped; recover: systemctl --user restart qwen4-35b-a3b"
        fi
        health_streak=0
      fi
      mem_streak=0
      [ "$DRY_RUN" = "1" ] || sleep 30   # cooldown while host recovers
    fi
  else
    if [ "$mem_streak" -ne 0 ]; then
      log "MemAvailable recovered (${avail_mib} MiB) — streak reset"
    fi
    mem_streak=0
  fi

  # ---------- guard 2: health ----------
  if [ "$HEALTH_ENABLED" = "1" ] && [ $((now - last_health_check)) -ge "$HEALTH_EVERY" ]; then
    last_health_check=$now
    if [ "$running" != "true" ]; then
      # Container stopped/exited: lifecycle belongs to docker's restart policy /
      # the systemd unit — health guard stays idle.
      health_streak=0
    elif [ "$now" -lt "$giveup_until" ]; then
      : # give-up cooldown (logged once at GIVE-UP; stay quiet to avoid spam)
    else
      up=$(container_uptime_s || echo 0)
      if [ "$up" -lt "$GRACE_S" ]; then
        if [ "$health_streak" -ne 0 ]; then
          log "health: container (re)starting — uptime ${up}s < grace ${GRACE_S}s, failures ignored, streak reset"
        fi
        health_streak=0
      elif curl -sf -m 5 "$HEALTH_URL" >/dev/null 2>&1; then
        if [ "$health_streak" -ge "$HEALTH_FAILS" ]; then
          log "health: endpoint recovered after ${health_streak} failed probes"
        fi
        health_streak=0
      else
        health_streak=$((health_streak + 1))
        log "WARN: health probe failed (${health_streak}/${HEALTH_FAILS}) — container up ${up}s, url=$HEALTH_URL"
        if [ "$health_streak" -ge "$HEALTH_FAILS" ]; then
          prune_restart_window
          if [ "${#restart_times[@]}" -ge "$RESTART_CAP" ]; then
            log "GIVE-UP: ${RESTART_CAP} restarts within ${RESTART_WINDOW_S}s — refusing to restart-loop; HUMAN INTERVENTION needed (docker logs --tail 50 $CONTAINER). Re-evaluating in ${RESTART_WINDOW_S}s."
            giveup_until=$((now + RESTART_WINDOW_S))
            health_streak=0
          elif [ "$DRY_RUN" = "1" ]; then
            log "DRY-RUN: would docker restart '$CONTAINER' now (not restarting)"
            health_streak=0
          else
            log "RESTART: docker restart '$CONTAINER' (health down ${health_streak} probes, uptime ${up}s)"
            if docker restart "$CONTAINER" >/dev/null 2>&1; then
              restart_times+=("$(date +%s)")
              log "restarted — model reload takes ~5 min; health guard idle during grace period"
            else
              log "ERROR: docker restart failed — will retry on next failure streak"
            fi
            health_streak=0
          fi
        fi
      fi
    fi
  fi

  sleep "$INTERVAL"
done
