"""Throughput / latency / concurrency / long-context benchmark for Qwen4-35B-A3B (stdlib only).

Measures per request via streaming: TTFT, decode tok/s (completion tokens after first token),
aggregate throughput across N concurrent requests, and cold/warm long-context prefill + decode.

Usage:
  QWEN4_BASE_URL=http://HOST:PORT python3 -I tests/bench.py single
  QWEN4_BASE_URL=http://HOST:PORT python3 -I tests/bench.py conc 1,2,4,8
  QWEN4_BASE_URL=http://HOST:PORT python3 -I tests/bench.py long 16000,64000
"""
import json
import os
import random
import statistics as st
import sys
import threading
import time
import urllib.request

ROOT = os.environ.get("QWEN4_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
if ROOT.endswith("/v1"):
    CHAT_URL = ROOT + "/chat/completions"
    MODELS_URL = ROOT + "/models"
else:
    CHAT_URL = ROOT + "/v1/chat/completions"
    MODELS_URL = ROOT + "/v1/models"

MODEL = os.environ.get("QWEN4_MODEL", "").strip()
if not MODEL:
    with urllib.request.urlopen(MODELS_URL, timeout=30) as r:
        MODEL = json.load(r)["data"][0]["id"]

CODING_PROMPTS = [
    "Write a Python LRU cache class with get/put in O(1), with type hints and docstrings, plus pytest tests.",
    "Implement a TypeScript debounce and throttle utility with full JSDoc and examples.",
    "Write a Go HTTP middleware that does rate limiting per IP using a token bucket. Include tests.",
    "Write a Rust function that parses a CSV line handling quoted fields and escaped quotes, with unit tests.",
    "Write a bash script that backs up a directory to a dated tar.gz, keeps the last 7, and logs to syslog.",
    "Implement Dijkstra's algorithm in Python with a heap, and explain its complexity.",
    "Write a React hook useFetch with abort support, caching and retries, in TypeScript.",
    "Write a SQL schema for a blog (users, posts, comments, tags) and 5 useful queries with indexes.",
]


def one(messages, max_tokens, out, effort="low"):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": effort,
    }
    t0 = time.time()
    first = None
    usage = None
    text_parts = []
    req = urllib.request.Request(CHAT_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])
            if ch.get("usage"):
                usage = ch["usage"]
            for c in ch.get("choices", []):
                dl = c.get("delta", {})
                if dl.get("content"):
                    text_parts.append(dl["content"])
                if first is None and (
                    dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning") or dl.get("tool_calls")
                ):
                    first = time.time()
    t1 = time.time()
    n = usage["completion_tokens"]
    out.append(
        {
            "ttft": first - t0,
            "total": t1 - t0,
            "ctoks": n,
            "ptoks": usage["prompt_tokens"],
            "decode_tps": max(n - 1, 1) / max(t1 - first, 1e-6),
            "content": "".join(text_parts),
        }
    )


def run_conc(c, max_tokens=1024, effort="low"):
    out = []
    ths = []
    t0 = time.time()
    for i in range(c):
        p = CODING_PROMPTS[i % len(CODING_PROMPTS)] + f" (variant {random.randint(0, 10**9)})"
        th = threading.Thread(target=one, args=([{"role": "user", "content": p}], max_tokens, out, effort))
        th.start()
        ths.append(th)
    for th in ths:
        th.join()
    wall = time.time() - t0
    tot = sum(o["ctoks"] for o in out)
    print(
        f"c={c:>2}  aggregate {tot / wall:7.1f} tok/s | per-req decode mean {st.mean(o['decode_tps'] for o in out):5.1f} "
        f"min {min(o['decode_tps'] for o in out):5.1f} tok/s | TTFT mean {st.mean(o['ttft'] for o in out):5.2f}s "
        f"| {tot} toks in {wall:.1f}s",
        flush=True,
    )
    return out


def filler(n_tokens_approx):
    salt = random.randint(0, 10**9)
    chunks = []
    i = 0
    while len(chunks) * 58 < n_tokens_approx:
        chunks.append(
            f"def handler_{salt}_{i}(req, ctx):\n"
            f'    """Handle request type {i}."""\n'
            f"    if req.get('kind') == {i}:\n"
            f"        return ctx.dispatch('{i}', req['payload'] * {i % 7 + 1})\n"
            f"    return None\n"
        )
        i += 1
    return salt, "\n".join(chunks)


def run_long(n):
    salt, ctx = filler(n)
    target_fn = f"handler_{salt}_6"
    msgs = [
        {
            "role": "user",
            "content": "Here is a module:\n```python\n"
            + ctx
            + "\n```\nWhich handler multiplies the payload by 7 when kind == 6? Give the exact function name, "
            "then write a short docstring improvement for it.",
        }
    ]
    out = []
    one(msgs, 512, out, effort="low")
    o = out[0]
    ok = target_fn in o["content"]
    print(
        f"ctx {o['ptoks']:>6} toks cold: TTFT {o['ttft']:6.2f}s (prefill {o['ptoks'] / o['ttft']:6.0f} tok/s) "
        f"decode {o['decode_tps']:5.1f} tok/s | needle={ok}",
        flush=True,
    )
    time.sleep(0.5)
    out = []
    one(msgs, 512, out, effort="low")
    o = out[0]
    ok2 = target_fn in o["content"]
    print(
        f"ctx {o['ptoks']:>6} toks warm (prefix cached): TTFT {o['ttft']:5.2f}s decode {o['decode_tps']:5.1f} tok/s | needle={ok2}",
        flush=True,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "single":
        for eff in ["low", "high"]:
            outs = []
            for _ in range(3):
                outs += run_conc(1, 2048, eff)
            print(
                f"  -> single-stream reasoning_effort={eff}: mean decode "
                f"{st.mean(o['decode_tps'] for o in outs):.1f} tok/s\n",
                flush=True,
            )
    elif mode == "conc":
        for c in [int(x) for x in sys.argv[2].split(",")]:
            run_conc(c, 1024)
    elif mode == "long":
        for n in [int(x) for x in sys.argv[2].split(",")]:
            run_long(n)
