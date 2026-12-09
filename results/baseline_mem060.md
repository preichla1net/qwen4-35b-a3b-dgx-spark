# Baseline MEM_FRACTION=0.60 — 2026-12-09 ~08:30 (vor Recreate auf 0.74)

## bench_quick (256 tok, mixed prompts)
- t0/off: mean 100.8 [128 74 122 67 112]   (Prod-Ziel: 100.7–102.1 ✓)
- t1/low: mean 75.7 [113 56 81 61 68]      (Prod-Ziel: 78.5–84.1, knapp darunter)
- t1/high: mean 76.2 [94 58 91 66 73]      (Prod-Ziel: 72.7–79.0 ✓)
- c4 agg (quick): 126.9                     (Prod-Ziel: 127.5–137.6)

## bench.py conc (1024 tok, effort=low, t=1.0/top_p=0.95/top_k=20)
- c=1: agg 61.9 | per-req 63.0 | TTFT 0.29s   (Prod-Doku: 99.6)
- c=2: agg 93.1 | per-req 55.4 | TTFT 0.30s
- c=4: agg 103.7 | per-req 40.0 | TTFT 0.23s  (Prod-Doku: 163.0)
- c=8: agg 191.1 | per-req 29.4 | TTFT 0.27s  (Prod-Doku: 226.1)

## bench.py long
- ctx 18392: cold TTFT 4.75s (prefill 3869 tok/s), decode 48.0 | warm TTFT 4.77s (KEIN cache-hit), decode 55.7
- ctx 75112: cold TTFT 23.36s (prefill 3216 tok/s), decode 51.6 | warm TTFT 19.94s, decode 62.0
- Prod-Ziel: 75–83 tok/s sustained @ 18K–154K, prefill 3331–4102, 99.55% prefix-hit -> 0.30s turn-2

## Auffälligkeiten
1. conc-Werte deutlich unter Doku (bes. c=1: 63 vs 99.6)
2. Warm-Läufe zeigen keinen Radix-Cache-Hit (TTFT bleibt gleich)
   → AUFGEKLÄRT 2026-12-09: siehe results/cache_investigation_2026-12-09.md.
   Level-2-Checkpointing spendiert den Mamba-State nur am letzten 256-Grenzwert von
   prompt+output; Prompt-Re-Send mit langer Ausgabe (bench.py-Methodik) kann ihn nie nutzen.
   Multi-Turn-Chat ( reale Nutzung) cached korrekt: ~99% Hit @ 250K Kontext, warm TTFT ~0.2s.
3. mem-watchdog ist auf diesem Host NICHT installiert
