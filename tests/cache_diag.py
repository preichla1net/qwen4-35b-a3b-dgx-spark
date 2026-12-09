#!/usr/bin/env python3
"""Prefix-cache diagnostic: identical prompt sent 3x, TTFT per run + cache metrics.

If radix/prefix caching works, run 2 and 3 should be dramatically faster than run 1.
"""
import json
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
METRICS = "http://127.0.0.1:8000/metrics"
PROMPT = ("Explain in detail how modern CPU cache hierarchies work, including L1, L2, "
          "L3 caches, write policies, replacement policies, and prefetching. " * 60)


def one_run():
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": True,
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ch = json.loads(line[6:])
            d = ch.get("choices", [{}])[0].get("delta", {})
            if d.get("content") or d.get("reasoning_content"):
                first = time.time() - t0
                break
    return first


for i in range(3):
    t = one_run()
    print(f"run {i + 1}: TTFT {t:.3f}s", flush=True)

try:
    with urllib.request.urlopen(METRICS, timeout=30) as r:
        txt = r.read().decode()
    hits = [ln for ln in txt.splitlines()
            if any(k in ln.lower() for k in ("cache_hit", "cached_tokens", "radix", "prefix"))
            and not ln.startswith("#")]
    print("--- metrics (cache-related) ---")
    for ln in hits[:15]:
        print(ln)
    if not hits:
        print("(keine cache-metriken gefunden)")
except Exception as e:
    print("metrics failed:", e)
