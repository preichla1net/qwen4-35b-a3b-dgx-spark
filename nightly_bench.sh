#!/bin/bash
# nightly_bench.sh — nightly canonical benchmark + CSV trend + threshold alerts.
#
# Scheduled as a Hermes cron job with no_agent=true (script-only, NO LLM during
# the measurement — the bench window is uncontended by construction):
#   daily 03:30 Europe/Berlin, script: /home/admin/qwen4-spark/nightly_bench.sh
#
# Output behavior (no_agent delivery: stdout is delivered verbatim; EMPTY stdout
# sends nothing — so healthy nights are silent by design):
#   OK night            -> no stdout, no chat message (CSV row + latest file still written)
#   problem detected    -> one ALERT line delivered to the chat inbox
#
# Files:
#   results/nightly_bench_<ts>.log  — full bench output + contention audit
#   results/nightly_trend.csv       — one row per night: date,time,low,high,max_run_req,status
#   results/nightly_latest.txt      — one-line summary of the most recent run
#
# Alert thresholds (verified targets 2026-12-09: low 99.7-99.8, high documented 79-85):
#   low < 95 or high < 75 tok/s   -> LOW/HIGH_BELOW_TARGET
#   contention audit max_run_req>1 -> CONTENDED(...)
#   no numbers parsed              -> BENCH_FAIL
#   server unhealthy               -> UNHEALTHY_SKIP + ALERT
set -u
cd /home/admin/qwen4-spark || exit 1
TS=$(date +%Y%m%d_%H%M%S)
LOG=results/nightly_bench_$TS.log
CSV=results/nightly_trend.csv
LATEST=results/nightly_latest.txt

if ! curl -sf -m 10 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  {
    echo "FATAL: server unhealthy at $(date -Is) — bench skipped"
    echo "investigate: docker ps; systemctl --user status qwen4-35b-a3b; journalctl --user -u qwen4-35b-a3b -n 20"
  } > "$LOG" 2>&1
  echo "$(date -Is) UNHEALTHY_SKIP server down — investigate: docker ps; systemctl --user status qwen4-35b-a3b" > "$LATEST"
  echo "ALERT: nightly bench SKIPPED — SGLang server unhealthy at $(date '+%F %R'). See results/nightly_latest.txt"
  exit 1
fi

{
  echo "=== nightly bench $TS ==="
  echo "server healthy; starting canonical bench.py single at $(date)"
  python3 -I -u tests/bench.py single 2>&1
  echo "=== bench exit: $? ==="
} > "$LOG" 2>&1

LOW=$(grep -oE 'reasoning_effort=low: mean decode [0-9.]+' "$LOG" | grep -oE '[0-9.]+$' | head -1)
HIGH=$(grep -oE 'reasoning_effort=high: mean decode [0-9.]+' "$LOG" | grep -oE '[0-9.]+$' | head -1)
# Contention audit: max #running-req across decode steps in the last 15 min (clean window = 1)
MAXRR=$(docker logs -t --since 15m qwen4-35b-a3b-sglang 2>&1 \
  | grep 'Decode batch' \
  | awk '{ rr=0; if (match($0,/running-req: [0-9]+/)) rr=substr($0,RSTART+13,RLENGTH-13)+0; if (rr>m) m=rr } END { print m+0 }')

STATUS=OK
if [ -z "$LOW" ] || [ -z "$HIGH" ]; then
  STATUS=BENCH_FAIL
else
  awk -v l="$LOW" 'BEGIN { exit !(l >= 95) }'  || STATUS="${STATUS}+LOW_BELOW_TARGET"
  awk -v h="$HIGH" 'BEGIN { exit !(h >= 75) }' || STATUS="${STATUS}+HIGH_BELOW_TARGET"
fi
if [ "$MAXRR" -gt 1 ]; then
  STATUS="${STATUS}+CONTENDED(max_run_req=$MAXRR)"
fi

[ -f "$CSV" ] || echo "date,time,low_tok_s,high_tok_s,max_run_req,status" > "$CSV"
echo "$(date +%F),$(date +%R),${LOW:-NA},${HIGH:-NA},$MAXRR,$STATUS" >> "$CSV"
echo "$(date '+%F %R') low=${LOW:-NA} high=${HIGH:-NA} audit_max_run_req=$MAXRR status=$STATUS log=$LOG" > "$LATEST"

case "$STATUS" in
  OK) ;;  # silent: CSV row + latest file are the record; no chat message on healthy nights
  *) echo "ALERT: nightly bench $STATUS (low=${LOW:-NA} high=${HIGH:-NA} max_run_req=$MAXRR) — details: $LOG" ;;
esac
exit 0
