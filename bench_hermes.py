#!/usr/bin/env python3
"""Streaming decode benchmark for the SGLang Qwen4 harness (stdlib only).

Usage: python3 sglang_bench.py [base_url] [model]
Counts streaming chunks (content + reasoning_content) like the Magnitude
baseline benchmark did, so tok/s numbers are comparable.
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b"
PROMPT = ("Write a detailed comparison of B-tree and LSM-tree indexes for a "
          "write-heavy OLTP workload. Cover write amplification, read paths, "
          "compaction, and bloom filters. Be thorough.")
MAX_TOKENS = 400


def run(reasoning_effort):
    req = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "stream": True,
            "reasoning_effort": reasoning_effort,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    ttft = None
    content_chunks = 0
    reasoning_chunks = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                content_chunks += 1
                if ttft is None:
                    ttft = time.time() - t0
            if delta.get("reasoning_content"):
                reasoning_chunks += 1
    elapsed = time.time() - t0
    total = content_chunks + reasoning_chunks
    decode_window = max(elapsed - (ttft or 0), 0.001)
    return {
        "reasoning_effort": reasoning_effort,
        "ttft_s": round(ttft or 0, 3),
        "content_chunks": content_chunks,
        "reasoning_chunks": reasoning_chunks,
        "total_chunks": total,
        "elapsed_s": round(elapsed, 2),
        "decode_tok_s": round(total / decode_window, 1),
    }


if __name__ == "__main__":
    for effort in ("low", "off"):
        print(json.dumps(run(effort), indent=2))
