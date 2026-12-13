#!/usr/bin/env bash
# mem-watchdog.sh — host memory + server-health protection for the Qwen4 SGLang container.
#
# TWO guards:
# 1. MEMORY: kill the container when MemAvailable stays below the threshold
#    (default 3072 MiB) for 3 consecutive 1s checks. On unified LPDDR5X the LLM
#    container is by far the largest consumer; killing it deterministically is
#    better than letting the kernel OOM-killer pick arbitrary victims.
#    After a memory kill the watchdog AUTO-RESTARTS the container once
#    MemAvailable recovers to a safe level (RECOVER_MIB), so the LLM comes back
#    on its own instead of staying down until a human reboots. Safety rails:
#      - RECOVERY_TIMEOUT_S: if MemAvailable does not recover within this
#        window after the kill, GIVE UP (something else holds the RAM) — log
#        loudly, do not restart.
#      - RECOVERY_CAP: at most RECOVERY_CAP recovery restarts per
#        RECOVERY_WINDOW_S. On cap exhaustion: GIVE-UP (log loudly) — a
#        fundamentally memory-hungry workload must not be restart-looped.
#      - RECOVER_GRACE_S: after a recovery restart the memory guard is paused
#        for this long so the model can reload (~300s) without being killed.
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
#   WATCHDOG_RECOVER_MIB          (default 10240; restart only when MemAvailable >= this)
#   WATCHDOG_RECOVERY_TIMEOUT_S   (default 600; give up if RAM does not free in time)
#   WATCHDOG_RECOVERY_CAP         (default 2 recovery restarts per window)
#   WATCHDOG_RECOVERY_WINDOW_S    (default 1800)
#   WATCHDOG_RECOVER_GRACE_S      (default 300; pause memory-kill after a recovery restart)
#   WATCHDOG_RECOVERY=0      disable the post-kill auto-restart (container left stopped;
#                            re-enable by setting it to 1 / removing the drop-in line)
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
RECOVER_MIB="${WATCHDOG_RECOVER_MIB:-10240}"
RECOVERY_TIMEOUT_S="${WATCHDOG_RECOVERY_TIMEOUT_S:-600}"
RECOVERY_CAP="${WATCHDOG_RECOVERY_CAP:-2}"
RECOVERY_WINDOW_S="${WATCHDOG_RECOVERY_WINDOW_S:-1800}"
RECOVER_GRACE_S="${WATCHDOG_RECOVER_GRACE_S:-300}"
RECOVERY_ENABLED="${WATCHDOG_RECOVERY:-1}"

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
recovery_pending=0
recovery_kill_time=0
recovery_times=()
mem_grace_until=0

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

# Drop recovery-restart timestamps older than the window (bash-5 safe under set -u).
prune_recovery_window() {
  local now cutoff t kept=()
  now=$(date +%s)
  cutoff=$((now - RECOVERY_WINDOW_S))
  for t in "${recovery_times[@]:-}"; do
    [ -n "$t" ] && [ "$t" -ge "$cutoff" ] && kept+=("$t")
  done
  if [ ${#kept[@]} -eq 0 ]; then recovery_times=(); else recovery_times=("${kept[@]}"); fi
}

if [ "$RECOVERY_ENABLED" = "1" ]; then
  recovery_desc="auto-restart when >=${RECOVER_MIB} MiB, timeout ${RECOVERY_TIMEOUT_S}s, cap ${RECOVERY_CAP}/${RECOVERY_WINDOW_S}s"
else
  recovery_desc="auto-restart OFF (left stopped; recover: systemctl --user restart qwen4-35b-a3b)"
fi
log "guards: memory-kill (<${THRESHOLD_MIB} MiB x3, ${recovery_desc}) + health-restart (${HEALTH_FAILS} failed probes every ${HEALTH_EVERY}s, grace ${GRACE_S}s, cap ${RESTART_CAP}/${RESTART_WINDOW_S}s) on '$CONTAINER' (dry_run=${DRY_RUN}, health=${HEALTH_ENABLED}, recovery=${RECOVERY_ENABLED})"

while true; do
  now=$(date +%s)
  running=$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo false)

  # ---------- guard 1: memory ----------
  avail_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
  if [ "$now" -ge "$mem_grace_until" ] && [ "${avail_mib:-999999}" -lt "$THRESHOLD_MIB" ] && [ "$running" = "true" ]; then
    mem_streak=$((mem_streak + 1))
    log "WARN: MemAvailable=${avail_mib} MiB < ${THRESHOLD_MIB} MiB (${mem_streak}/3)"
    if [ "$mem_streak" -ge 3 ]; then
      if [ "$DRY_RUN" = "1" ]; then
        log "DRY-RUN: would docker kill '$CONTAINER' now (not killing)"
      else
        log "KILL: docker kill '$CONTAINER' (MemAvailable=${avail_mib} MiB)"
        if docker kill "$CONTAINER"; then
          if [ "$RECOVERY_ENABLED" = "1" ]; then
            log "killed — auto-restart armed: will restart when MemAvailable >= ${RECOVER_MIB} MiB"
            recovery_pending=1
            recovery_kill_time=$now
          else
            log "killed — container left stopped (auto-restart disabled); recover: systemctl --user restart qwen4-35b-a3b"
          fi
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

  # ---------- recovery: auto-restart after a memory kill once RAM frees ----------
  if [ "$RECOVERY_ENABLED" = "1" ] && [ "$recovery_pending" = "1" ]; then
    running_now=$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || echo false)
    if [ "$running_now" != "true" ]; then
      avail_now=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
      elapsed=$(( now - recovery_kill_time ))
      if [ "$avail_now" -ge "$RECOVER_MIB" ]; then
        prune_recovery_window
        if [ "${#recovery_times[@]}" -ge "$RECOVERY_CAP" ]; then
          log "GIVE-UP: ${RECOVERY_CAP} recovery restarts within ${RECOVERY_WINDOW_S}s — RAM keeps hitting the limit; HUMAN INTERVENTION (consider lowering MEM_FRACTION or CONTEXT_LENGTH in ~/qwen4-spark/.env). Recovery stopped."
          recovery_pending=0
        elif [ "$DRY_RUN" = "1" ]; then
          log "DRY-RUN: would docker start '$CONTAINER' now (MemAvailable=${avail_now} MiB)"
          recovery_pending=0
        else
          log "RECOVER: docker start '$CONTAINER' (MemAvailable=${avail_now} MiB, waited ${elapsed}s since kill)"
          if docker start "$CONTAINER" >/dev/null 2>&1; then
            recovery_times+=("$(date +%s)")
            recovery_pending=0
            mem_grace_until=$(( now + RECOVER_GRACE_S ))
            log "recovered — model reload takes ~5 min; memory guard paused until $(date -d "@$mem_grace_until" '+%T')"
          else
            log "ERROR: docker start failed — will retry on next tick"
          fi
        fi
      elif [ "$elapsed" -ge "$RECOVERY_TIMEOUT_S" ]; then
        log "GIVE-UP: MemAvailable still ${avail_now} MiB (< ${RECOVER_MIB}) after ${elapsed}s — another process likely holds the RAM; HUMAN INTERVENTION. Recovery stopped."
        recovery_pending=0
      fi
      # else: still waiting for RAM to free (no log spam)
    else
      # container running again (manual restart or docker policy) — cancel recovery
      log "recovery: container is running again — cancelling pending auto-restart"
      recovery_pending=0
    fi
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