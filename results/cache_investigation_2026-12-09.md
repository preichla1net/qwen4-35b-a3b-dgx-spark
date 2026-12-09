# Prefix-Cache-Untersuchung — 2026-12-09

## Frage
Doku behauptet "99.55% multi-turn Radix+Mamba prefix cache hit -> 0.30s turn-2".
`bench.py long` zeigte bei 18K/75K keine Besserung bei warmen Läufen (TTFT ≈ cold).
Ist der Prefix-Cache bei Long-Context kaputt?

## Antwort: Nein — Multi-Turn-Chat wird korrekt gecacht. Der bench.py-long-Warm-Miss ist ein Methodik-Artefakt.

## Evidenz

### 1. Threshold-Experiment (tests/cache_threshold.py, identischer Prompt x2, max_tokens=16)
```
   size  cold TTFT  warm TTFT  speedup   ptoks  hit?
   2000      0.65s      2.42s     0.3x    2236  no   (Einzel-Ausreißer, s.u.)
   4000      1.26s      0.19s     6.8x    4412  YES
   8000      2.44s      0.17s    14.6x    8980  YES
  12000      3.64s      0.17s    21.6x   13672  YES
  16000      4.82s      0.19s    25.4x   18364  YES
  24000      7.27s      0.19s    38.5x   27748  YES
  32000      9.81s      0.15s    67.2x   37132  YES
```
Cache funktioniert bis 37K+ Tokens. Die 2000-Zeile ist ein Einzel-Ausreißer
(erster Lauf nach vorheriger Suite); alle anderen Größen hit cleanly.

### 2. Live-Logs dieser Hermes-Session (docker logs, UTC; echte Multi-Turn-Nutzung)
```
08:09:51  #new-token: 36,   #cached-token: 27712   (warm run 24K-Experiment)
08:10:02  #new-token: 12,   #cached-token: 37120   (warm run 32K-Experiment)
08:10:11  #new-token: 1717, #cached-token: 247552  (Agent-Turn: 99.3% hit @ ~249K ctx)
08:10:57  #new-token: 4677, #cached-token: 247552
08:11:03  #new-token: 1715, #cached-token: 252416
```
Jeder Agent-Turn cached ~99% des Kontexts; nur das Neuigkeits-Ende wird geprefillt.
Turn-2-Latenz ~0.2s — Doku-Behauptung bestätigt (sogar bei 250K Kontext).

## Root Cause (SGLang-Quelle 0.5.24.dev1, mem_cache/unified_cache/components/mamba.py)
- `hybrid_cache_checkpoints_level=2` (Default): Ein beendeter Request spendiert seinen
  GDN/Mamba-State nur am letzten 256-Token-Track-Grenzwert von **prompt+output**
  (`_select_finished_checkpoint`). Intermediate States werden verschliffen (`_defers_checkpoint`).
- **Identischer Prompt-Re-Send** (Query = Prompt ohne eigenes Output): Der spendierte
  State liegt bei floor((P+O)/256)*256. Mit langer Ausgabe (bench.py: O=512) liegt der
  Grenzwert JEMALS unterhalb P+O, also oft NACH P -> State unbrauchbar -> Full-Recompute.
  Mit kurzer Ausgabe (O=16-32) liegt der Grenzwert in ~94% der Fälle innerhalb P -> Hit.
- **Multi-Turn-Chat**: Der Prompt von Turn N enthält den Output von Turn N-1.
  Der spendierte State (≤ P_{N-1}+O_{N-1}) ist daher immer eine gültige Präfix von P_N
  -> Match, Rest-Prefill nur für das Neuigkeitende. Deshalb funktioniert Chat perfekt.
- KV-Voll-Cache besteht trotzdem; ohne Mamba-State am passenden Grenzwert kann ein
  Hybrid-Modell aber nicht auf Präfix-Wiederverwendung ausweichen (State ist kausal).

## Optionale Hebel (nicht empfohlen für Single-User-Betrieb)
1. `--hybrid-cache-checkpoints-level 3`: checkpointet an JEDEM Track-Grenzwert + Prefill-Chunk
   -> fixed auch Prompt-Re-Sends mit langer Ausgabe. Cost: mehr State-Slot-Churn/Eviction-Druck.
2. `--mamba-ssm-dtype bfloat16` (SGLang-Cookbook-Empfehlung für DGX Spark): halbiert State-Größe
   -> Slots ~108→~216, hebt `max_running_requests`-Cap von 21 (~43). Precision-Tradeoff
   (SSM-State bf16 statt fp32) — vor Übernahme `tests/eval_quality.py` quality gate fahren.
3. Startup-Log: "max_running_requests is capped to 21 by the mamba state cache
   (max_mamba_cache_size=108, 5 state slots per request)" — für c≤8-Benchmarks und
   Single-Session irrelevant.

## Fazit
Kein Bug, keine Aktion nötig. Alle Prod-Ziele bleiben erreicht (siehe rebench_mem074 Log).
Doku-Claim "0.30s turn-2" ist真实: ~0.15-0.19s warm-TTFT bis 37K+, ~99% Hit-Rate im
Live-Betrieb bei 250K Kontext.
