"""Quick decode benchmark for Qwen4-35B-A3B (stdlib only).

5 mixed code+prose prompts x 2 runs, 256 output tokens:
  t0/off   = greedy, thinking off (deterministic throughput baseline)
  t1/low   = temperature 1.0, top_p 0.95, top_k 20, reasoning_effort=low (fast agent)
  t1/high  = temperature 1.0, top_p 0.95, top_k 20, reasoning_effort=high (Qwen4 default)
plus aggregate tok/s with 4 concurrent requests (t1/low, 512 tokens each).

Usage:
  python3 -I tests/bench_quick.py [http://HOST:PORT]
  QWEN4_BASE_URL=http://HOST:PORT python3 -I tests/bench_quick.py
"""
import json
import os
import statistics as st
import sys
import threading
import time
import urllib.request

ROOT = (
    sys.argv[1].rstrip("/")
    if len(sys.argv) > 1
    else os.environ.get("QWEN4_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
)
if ROOT.endswith("/v1/chat/completions"):
    CHAT_URL = ROOT
    MODELS_URL = ROOT.rsplit("/chat/completions", 1)[0] + "/models"
elif ROOT.endswith("/v1"):
    CHAT_URL = ROOT + "/chat/completions"
    MODELS_URL = ROOT + "/models"
else:
    CHAT_URL = ROOT + "/v1/chat/completions"
    MODELS_URL = ROOT + "/v1/models"

MODEL = os.environ.get("QWEN4_MODEL", "").strip()
if not MODEL:
    with urllib.request.urlopen(MODELS_URL, timeout=30) as r:
        MODEL = json.load(r)["data"][0]["id"]

P = [
    "Write a Python function to merge two sorted lists, with a docstring.",
    "Explain how TCP slow start works.",
    "Write a TypeScript class for a min-heap.",
    "Summarize the causes of the French Revolution.",
    "Write a bash script that finds the 10 largest files under a directory.",
]


def run(prompt, temp, effort, n=256, res=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body["reasoning_effort"] = effort
        if temp > 0:
            body["top_p"] = 0.95
            body["top_k"] = 20

    first = None
    u = None
    req = urllib.request.Request(CHAT_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ch = json.loads(line[6:])
            if ch.get("usage"):
                u = ch["usage"]
            for c in ch.get("choices", []):
                d = c.get("delta", {})
                if first is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                    first = time.time()
    t_end = time.time()
    ctoks = u["completion_tokens"]
    if res is not None:
        res.append(ctoks)
    return max(ctoks - 1, 1) / max(t_end - first, 1e-6)


run(P[0], 0.0, "off", 32)  # warmup
out = [f"model={MODEL}"]
for temp, effort in [(0.0, "off"), (1.0, "low"), (1.0, "high")]:
    per = [st.mean([run(p, temp, effort) for _ in range(2)]) for p in P]
    out.append(f"t{temp:g}/{effort}: mean {st.mean(per):5.1f} [{' '.join(f'{x:.0f}' for x in per)}]")

res = []
t0 = time.time()
ths = [threading.Thread(target=run, args=(P[i], 1.0, "low", 512, res)) for i in range(4)]
for t in ths:
    t.start()
for t in ths:
    t.join()
out.append(f"c4 agg {sum(res) / (time.time() - t0):5.1f}")
print(" | ".join(out), flush=True)
