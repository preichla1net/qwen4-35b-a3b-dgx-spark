#!/bin/bash
# Re-benchmark nach MEM_FRACTION 0.60 -> 0.74 (Prod-Wert aus SESSION-REPORT).
# Erstellt den SGLang-Container neu, wartet auf Health, läuft die volle Suite.
# ROLLBACK bei Problemen:
#   sed -i 's/^MEM_FRACTION=.*/MEM_FRACTION=0.60/' /home/admin/qwen4-spark/.env
#   docker compose -f /home/admin/qwen4-spark/docker-compose.yml up -d --force-recreate
set -u
cd /home/admin/qwen4-spark
OUT=results/rebench_mem074_$(date +%Y%m%d_%H%M%S).log
exec > >(tee "$OUT") 2>&1
echo "=== START $(date) ==="
echo "--- RAM vorab ---"; free -g | head -2
echo "--- .env MEM_FRACTION ---"; grep -E "^MEM_FRACTION" .env
# 30s Pause, damit der aktuelle Agent-Turn zu Ende generiert werden kann, bevor der Container stoppt
echo "--- Restart in 30s (Session evtl. kurz nicht erreichbar) ---"; sleep 30
docker compose up -d --force-recreate
echo "=== warte auf Health (max 15 min) ==="
ok=0
for i in $(seq 1 180); do
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health 2>/dev/null || true)
  if [ "$code" = "200" ]; then echo "HEALTHY nach ~$((i * 5))s"; ok=1; break; fi
  sleep 5
done
if [ "$ok" != "1" ]; then echo "FEHLER: Server nach 15 min nicht healthy — ROLLBACK noetig!"; exit 1; fi
curl -s http://127.0.0.1:8000/get_server_info | python3 -c "import json,sys; d=json.load(sys.stdin); print('mem_fraction_static =', d['mem_fraction_static'], '| context =', d['context_length'], '| spec =', d.get('speculative_algorithm'))"
echo "--- RAM nach Start ---"; free -g | head -2
sleep 45
echo "=== bench_quick (t0/off, t1/low, t1/high, c4) ==="
python3 -I tests/bench_quick.py http://127.0.0.1:8000 2>&1
echo "=== conc 1,2,4,8 ==="
timeout 400 python3 -I tests/bench.py conc 1,2,4,8 2>&1
echo "=== long 16000,64000 ==="
timeout 500 python3 -I tests/bench.py long 16000,64000 2>&1
echo "=== api_test (Quality-Smoke, nicht fatal) ==="
timeout 600 python3 -I tests/api_test.py 2>&1 | tail -15 || true
echo "=== DONE $(date) ==="
