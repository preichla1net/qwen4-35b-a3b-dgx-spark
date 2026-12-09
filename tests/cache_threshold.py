#!/usr/bin/env python3
"""Find the prefix-cache size threshold: identical prompt sent 2x per size.

Sizes ascending, unique salt per size (no cross-size prefix matches).
A 'hit' = warm TTFT < 50% of cold TTFT.
"""
import json
import random
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"


def filler(n_tokens, salt):
    chunks = []
    i = 0
    while len(chunks) * 58 < n_tokens:
        chunks.append(
            f"def handler_{salt}_{i}(req, ctx):\n"
            f'    """Handle request type {i}."""\n'
            f"    if req.get('kind') == {i}:\n"
            f"        return ctx.dispatch('{i}', req['payload'] * {i % 7 + 1})\n"
            f"    return None\n"
        )
        i += 1
    return "\n".join(chunks)


def one(prompt):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Module:\n```python\n" + prompt + "\n```\nName the first handler."}],
        "max_tokens": 16,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    ptoks = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            ch = json.loads(line[6:])
            if ch.get("usage"):
                ptoks = ch["usage"]["prompt_tokens"]
            for c in ch.get("choices", []):
                d = c.get("delta", {})
                if first is None and (d.get("content") or d.get("reasoning_content")):
                    first = time.time() - t0
    return first, ptoks


print(f"{'size':>7} {'cold TTFT':>10} {'warm TTFT':>10} {'speedup':>8} {'ptoks':>7}  hit?")
for n in (2000, 4000, 8000, 12000, 16000, 24000, 32000):
    salt = random.randint(0, 10**9)
    prompt = filler(n, salt)
    c1, p1 = one(prompt)
    c2, _ = one(prompt)
    hit = "YES" if c2 < 0.5 * c1 else "no"
    print(f"{n:>7} {c1:>9.2f}s {c2:>9.2f}s {c1 / max(c2, 1e-6):>7.1f}x {p1:>7}  {hit}", flush=True)
