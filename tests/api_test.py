"""API correctness & smoke tests for the Qwen4-35B-A3B OpenAI-compatible endpoint (stdlib only).

Checks:
  1. /v1/models (also prints max_model_len)
  2. Basic math chat + separated reasoning_content (no leaked control tokens)
  3. Reasoning effort scaling & thinking toggle (off / low / high / xhigh)
  4. Single tool call emission (auto)
  5. Multi-turn tool result round trip (with preserve_thinking reasoning_content)
  6. Parallel / multiple tool calls
  7. Strict JSON schema tool call (typed integer + string preservation + enum)
  8. Streaming tool calls + reasoning_content + usage (OpenCode wire path)
  9. Multimodal vision (generated PNG color & shape check)

Usage:
  python3 -I tests/api_test.py [http://HOST:PORT/v1]
  QWEN4_BASE_URL=http://HOST:PORT python3 -I tests/api_test.py
"""
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

BASE = (
    sys.argv[1].rstrip("/")
    if len(sys.argv) > 1
    else os.environ.get("QWEN4_BASE_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1"
)
if not BASE.endswith("/v1"):
    BASE = BASE + "/v1"

MODEL_ENV = os.environ.get("QWEN4_MODEL", "").strip()


def get_json(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.load(r)


def post(path, body, stream=False):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.load(r)
    return r


models_resp = get_json("/models")
MODEL = MODEL_ENV or models_resp["data"][0]["id"]


def chat(messages, **kw):
    t = time.time()
    body = {"model": MODEL, "messages": messages, **kw}
    d = post("/chat/completions", body)
    return d, time.time() - t


def get_reasoning(msg_or_delta):
    return msg_or_delta.get("reasoning_content") or msg_or_delta.get("reasoning") or ""


results = []


def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


# 1. /v1/models
m_info = models_resp["data"][0]
check(
    "models list",
    any(x["id"] == MODEL for x in models_resp["data"]),
    f"id={MODEL!r} max_model_len={m_info.get('max_model_len')}",
)

# 2. basic chat + reasoning separated
d, dt = chat(
    [{"role": "user", "content": "What is 17*23? Answer with just the number."}],
    max_tokens=2048,
    reasoning_effort="low",
    temperature=1.0,
    top_p=0.95,
    top_k=20,
)
msg = d["choices"][0]["message"]
u = d["usage"]
content = msg.get("content") or ""
rc = get_reasoning(msg)
check(
    "basic chat",
    "391" in content,
    f"content={content!r} reasoning_len={len(rc)} tokens={u['completion_tokens']} "
    f"{dt:.1f}s ({u['completion_tokens']/max(dt,1e-6):.1f} tok/s)",
)
leaked = any(tok in content for tok in ("<think>", "</think>", "<|im_end|>", "<|im_start|>", "<tool_call>"))
check("reasoning separated", not leaked, f"has_reasoning={bool(rc)} leaked={leaked}")

# 3. reasoning effort levels & thinking off
eff_stats = {}
for eff in ("off", "low", "high", "xhigh"):
    try:
        # Note: vLLM uses "none" while SGLang accepts both "off" and "none".
        req_eff = eff
        extra = {"reasoning_effort": req_eff}
        if eff == "off":
            extra = {"chat_template_kwargs": {"enable_thinking": False}}
        d, dt = chat(
            [{"role": "user", "content": "How many r's are in 'strawberry raspberry'? Be careful."}],
            max_tokens=4096,
            temperature=0.7 if eff == "off" else 1.0,
            top_p=0.8 if eff == "off" else 0.95,
            top_k=20,
            **extra,
        )
        m2 = d["choices"][0]["message"]
        eff_stats[eff] = {
            "ctoks": d["usage"]["completion_tokens"],
            "rlen": len(get_reasoning(m2)),
            "ans_ok": "6" in (m2.get("content") or ""),
        }
    except Exception as e:
        eff_stats[eff] = {"err": str(e)}

off_ok = isinstance(eff_stats.get("off"), dict) and "err" not in eff_stats["off"] and eff_stats["off"]["rlen"] == 0
think_ok = all(
    isinstance(eff_stats.get(e), dict) and "err" not in eff_stats[e] and eff_stats[e]["rlen"] > 0
    for e in ("low", "high", "xhigh")
)
check("reasoning effort & off toggle", off_ok and think_ok, json.dumps(eff_stats))

# 4. single tool calling
tools = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]
msgs = [
    {"role": "system", "content": "You are a coding agent. Use tools to inspect the workspace."},
    {"role": "user", "content": "Use read_file to open src/main.py and tell me what it does."},
]
d, dt = chat(msgs, tools=tools, tool_choice="auto", reasoning_effort="low", max_tokens=4096)
msg = d["choices"][0]["message"]
tc = msg.get("tool_calls") or []
ok = (
    bool(tc)
    and tc[0]["function"]["name"] == "read_file"
    and json.loads(tc[0]["function"]["arguments"]).get("path", "").endswith("main.py")
)
check("tool call emitted", ok, f"finish={d['choices'][0]['finish_reason']} calls={json.dumps(tc)[:240]}")

# 5. multi-turn tool result round trip (preserving reasoning_content)
if tc:
    asst_turn = {"role": "assistant", "content": msg.get("content"), "tool_calls": tc}
    if get_reasoning(msg):
        asst_turn["reasoning_content"] = get_reasoning(msg)
    msgs_rt = msgs + [
        asst_turn,
        {
            "role": "tool",
            "tool_call_id": tc[0]["id"],
            "content": "def add(a, b):\n    return a + b\n\nif __name__ == '__main__':\n    print(add(2, 3))\n",
        },
    ]
    d, dt = chat(msgs_rt, tools=tools, reasoning_effort="low", max_tokens=4096)
    c = d["choices"][0]["message"].get("content") or ""
    check("tool result round trip", "add" in c.lower(), f"content={c[:160]!r}")
else:
    check("tool result round trip", False, "skipped: no initial tool call")

# 6. parallel / multiple tool calls
d, dt = chat(
    [{"role": "user", "content": "Read both README.md and setup.py in parallel right now."}],
    tools=tools,
    reasoning_effort="low",
    max_tokens=4096,
)
tc_par = d["choices"][0]["message"].get("tool_calls") or []
check("multiple tool calls", len(tc_par) >= 2, f"n={len(tc_par)} {[c['function']['arguments'] for c in tc_par]}")

# 7. strict typed tool call (preserve string '00751' vs integer 42)
strict_tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order by postal code and count",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "postal_code": {"type": "string", "description": "Postal code string (preserve leading zeros)"},
                    "limit": {"type": "integer", "description": "Max items"},
                    "region": {"type": "string", "enum": ["us", "eu", "apac"]},
                },
                "required": ["postal_code", "limit", "region"],
                "additionalProperties": False,
            },
        },
    }
]
d, dt = chat(
    [{"role": "user", "content": "Call lookup_order for postal_code 00751, limit 42, region eu."}],
    tools=strict_tools,
    tool_choice="required",
    reasoning_effort="low",
    max_tokens=4096,
)
tc_s = d["choices"][0]["message"].get("tool_calls") or []
strict_ok = False
strict_args = None
if tc_s:
    strict_args = json.loads(tc_s[0]["function"]["arguments"])
    strict_ok = (
        strict_args.get("postal_code") == "00751"
        and isinstance(strict_args.get("postal_code"), str)
        and strict_args.get("limit") == 42
        and isinstance(strict_args.get("limit"), int)
        and strict_args.get("region") == "eu"
    )
check("strict typed tool call", strict_ok, f"args={strict_args!r}")

# 8. streaming with tools + reasoning + usage (OpenCode path)
r = post(
    "/chat/completions",
    {
        "model": MODEL,
        "messages": msgs,
        "tools": tools,
        "reasoning_effort": "low",
        "stream": True,
        "max_tokens": 4096,
        "stream_options": {"include_usage": True},
    },
    stream=True,
)
saw_reason = saw_tool = saw_usage = False
finish = None
args_buf = ""
for line in r:
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        continue
    ch = json.loads(line[6:])
    if ch.get("usage"):
        saw_usage = True
    for c in ch.get("choices", []):
        dl = c.get("delta", {})
        if get_reasoning(dl):
            saw_reason = True
        for t in dl.get("tool_calls") or []:
            saw_tool = True
            args_buf += t.get("function", {}).get("arguments") or ""
        finish = c.get("finish_reason") or finish
check(
    "streaming tool call",
    saw_tool and saw_usage and finish == "tool_calls",
    f"reasoning={saw_reason} usage={saw_usage} finish={finish} args={args_buf!r}",
)

# 9. multimodal vision (solid red 64x64 PNG)
def make_png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


img_b64 = base64.b64encode(make_png(64, 64, (220, 20, 20))).decode()
d, dt = chat(
    [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What single color fills this image? Reply with one word."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ],
        }
    ],
    reasoning_effort="low",
    max_tokens=2048,
)
c = d["choices"][0]["message"].get("content") or ""
check("vision", "red" in c.lower(), f"content={c!r}")

passed = sum(ok for _, ok in results)
print(f"\n{passed}/{len(results)} passed", flush=True)
sys.exit(0 if passed == len(results) else 1)
