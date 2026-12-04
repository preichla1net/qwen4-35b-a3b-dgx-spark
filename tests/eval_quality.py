"""Deterministic quality & accuracy gate for Qwen4-35B-A3B optimizations (stdlib only).

Evaluates 4 hard categories + logprob/token distribution fidelity against a reference:
  1. Coding unit tests (6 tasks executed in isolated Python subprocesses)
  2. Math & multi-step reasoning (6 tasks, exact grading)
  3. Strict JSON & typed tool-call schema adherence (4 tasks)
  4. Long-context 24K-token multi-hop recall + unreported-fact refusal (4 assertions)
  5. Logprob / greedy token-agreement probe (4 prompts x 32 tokens)

Usage:
  # Establish lossless BF16 reference:
  QWEN4_BASE_URL=http://127.0.0.1:8000 python3 -I tests/eval_quality.py --save-ref results/ref_bf16.json

  # Gate any Phase 3 lossy candidate against BF16 reference:
  QWEN4_BASE_URL=http://127.0.0.1:8000 python3 -I tests/eval_quality.py --compare-ref results/ref_bf16.json --save-out results/eval_nvfp4.json
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.environ.get("QWEN4_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
if ROOT.endswith("/v1"):
    BASE = ROOT
else:
    BASE = ROOT + "/v1"

MODEL = os.environ.get("QWEN4_MODEL", "").strip()
if not MODEL:
    with urllib.request.urlopen(BASE + "/models", timeout=30) as r:
        MODEL = json.load(r)["data"][0]["id"]


def chat(messages, **kw):
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        **kw,
    }
    req = urllib.request.Request(
        BASE + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def extract_python_code(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return m[-1] if m else text


def run_py_tests(code, test_harness):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + test_harness + "\n")
        path = f.name
    try:
        proc = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=10)
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip()[:300]
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---- 1. EXECUTABLE CODING UNIT TESTS (6 tasks) ----
CODING_TASKS = [
    (
        "lru_cache",
        "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returning -1 if missing) "
        "and `put(key: int, value: int) -> None`, both O(1). Return only Python code inside a ```python``` block.",
        """
c = LRUCache(2)
c.put(1, 1); c.put(2, 2); assert c.get(1) == 1
c.put(3, 3); assert c.get(2) == -1
c.put(4, 4); assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
c.put(3, 30); c.put(5, 5); assert c.get(4) == -1 and c.get(3) == 30
c1 = LRUCache(1); c1.put(1, 10); c1.put(2, 20); assert c1.get(1) == -1 and c1.get(2) == 20
print("OK")
""",
    ),
    (
        "merge_intervals",
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges "
        "overlapping or touching intervals (e.g. [1,3] and [3,5] -> [1,5]) and returns sorted merged intervals. "
        "Return only Python code inside a ```python``` block.",
        """
assert merge_intervals([]) == []
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[5,6],[1,3],[3,5]]) == [[1,6]]
assert merge_intervals([[-10,-5],[-7,-2],[0,0],[0,1]]) == [[-10,-2],[0,1]]
assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]
print("OK")
""",
    ),
    (
        "expr_eval",
        "Write a Python function `calc(expr: str) -> float` that evaluates arithmetic expressions with `+`, `-`, `*`, `/`, "
        "parentheses, spaces, floats/ints, and unary `-`/`+`. Do NOT use `eval`, `exec`, or `ast`. "
        "Return only Python code inside a ```python``` block.",
        """
assert abs(calc("2 + 3 * 4") - 14.0) < 1e-9
assert abs(calc("(2 + 3) * (4 - 1.5)") - 12.5) < 1e-9
assert abs(calc("-3 + -(2 * -4)") - 5.0) < 1e-9
assert abs(calc("10 / 4 / 2") - 1.25) < 1e-9
assert abs(calc("1 - 2 - 3 + 4") - 0.0) < 1e-9
print("OK")
""",
    ),
    (
        "topo_sort",
        "Write a Python function `topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` that returns "
        "the lexicographically smallest valid topological ordering of a DAG, raising `ValueError` if a cycle exists. "
        "Each edge (u, v) means u must come before v. Return only Python code inside a ```python``` block.",
        """
assert topo_sort(["c","a","b"], [("b","c")]) == ["a","b","c"]
assert topo_sort(["d","c","b","a"], [("d","a"),("b","a"),("c","b")]) == ["c","b","d","a"]
try:
    topo_sort(["a","b"], [("a","b"),("b","a")])
    assert False, "expected ValueError"
except ValueError:
    pass
print("OK")
""",
    ),
    (
        "csv_parse",
        "Write a Python function `parse_csv_line(line: str) -> list[str]` implementing RFC-4180 CSV parsing "
        "(comma delimiter, double-quoted fields containing commas or escaped `\"\"`, preserving trailing empty fields). "
        "Do NOT import `csv`. Return only Python code inside a ```python``` block.",
        '''
assert parse_csv_line('a,b,c') == ['a', 'b', 'c']
assert parse_csv_line('a,"b,c",d') == ['a', 'b,c', 'd']
assert parse_csv_line('"he said ""hi""",123,') == ['he said "hi"', '123', '']
assert parse_csv_line(',,') == ['', '', '']
assert parse_csv_line('""') == ['']
print("OK")
''',
    ),
    (
        "token_bucket",
        "Write a Python class `TokenBucket(capacity: float, rate: float, now_fn)` where `now_fn()` returns current "
        "seconds as float. Starts full at `capacity`. Implement `allow(cost: float = 1.0) -> bool` that refills tokens "
        "by `(now - last) * rate` capped at `capacity`, then deducts `cost` and returns True iff available >= cost. "
        "Return only Python code inside a ```python``` block.",
        """
t = [0.0]
tb = TokenBucket(5.0, 2.0, lambda: t[0])
assert tb.allow(3.0) is True
assert tb.allow(3.0) is False
assert tb.allow(2.0) is True
assert tb.allow(0.1) is False
t[0] = 1.5  # +3.0 tokens
assert tb.allow(3.0) is True
t[0] = 100.0  # capped at 5.0
assert tb.allow(5.0) is True
assert tb.allow(0.1) is False
print("OK")
""",
    ),
]

# ---- 2. MATH & REASONING (6 tasks) ----
MATH_TASKS = [
    ("mod_pow", "Compute (7^53) mod 13. Put the final integer inside \\boxed{...}.", "11"),
    ("derangements", "How many derangements (permutations with no fixed points) exist of 6 distinct items? Put the exact integer inside \\boxed{...}.", "265"),
    ("finance_reconcile", "An invoice is $5,150.00. A cancelled retainer of $600.00 and a credit note of $275.50 are deducted. Separately, an expense of 184.75 EUR is converted at 1.08 USD/EUR and added. What is the exact final total in USD to 2 decimal places? Put just the number (no $ sign) inside \\boxed{...}.", "4474.03"),
    ("simpsons_paradox", "Variant A: Mobile 400/1000 (40%), Desktop 80/100 (80%). Variant B: Mobile 35/100 (35%), Desktop 750/1000 (75%). Should we ship Variant A or Variant B? Answer with just `A` or `B` inside \\boxed{...}.", "A"),
    ("fencing_token", "In a distributed storage service using monotonically increasing fencing tokens per lease, Worker 2 holds lease #34 and legitimately issues TWO sequential writes both tagged with token #34 while stale Worker 1 sends a delayed write tagged with token #33. Should the storage check be `token > last_seen`, `token >= last_seen`, or `token != last_seen`? Put the exact expression inside \\boxed{...}.", "token >= last_seen"),
    ("stars_bars", "How many non-negative integer solutions does x1 + x2 + x3 + x4 = 12 have with x1 >= 2 and x2 >= 1? Put the exact integer inside \\boxed{...}.", "220"),
]


def extract_boxed(text):
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m[-1].strip()
    return text.strip().splitlines()[-1].strip()


# ---- 3. STRICT JSON & TOOL SCHEMA (4 tasks) ----
def run_structured_eval():
    res = []
    # 3a. Strict JSON extraction
    d = chat(
        [
            {
                "role": "user",
                "content": (
                    "Extract a single JSON object (no markdown fences, no commentary) with keys "
                    "`invoice_id` (string), `net_usd` (number), `items_count` (integer), `unbilled_vendors` (array of strings) "
                    "from: 'Inv #9921 from Nova Systems billed $3,200.00 across 3 line items; a $450.25 credit was applied. "
                    "Note: Datadog has not billed yet.'"
                ),
            }
        ],
        reasoning_effort="low",
        max_tokens=2048,
    )
    txt = (d["choices"][0]["message"].get("content") or "").strip()
    ok = False
    try:
        obj = json.loads(txt)
        ok = (
            "9921" in str(obj.get("invoice_id", ""))
            and abs(float(obj.get("net_usd", 0)) - 2749.75) < 1e-6
            and obj.get("items_count") == 3
            and isinstance(obj.get("items_count"), int)
            and any("datadog" in v.lower() for v in obj.get("unbilled_vendors", []))
        )
    except Exception:
        pass
    res.append(("json_extract", ok, txt[:140]))

    # 3b. Typed tool call preserving leading zeros
    tools = [
        {
            "type": "function",
            "function": {
                "name": "create_ticket",
                "description": "Create an incident ticket",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "severity": {"type": "integer"},
                        "service": {"type": "string", "enum": ["billing", "auth", "search"]},
                    },
                    "required": ["code", "severity", "service"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    d = chat(
        [{"role": "user", "content": "File a severity 1 ticket for the billing service with code 00419."}],
        tools=tools,
        tool_choice="auto",
        reasoning_effort="low",
        max_tokens=2048,
    )
    tc = d["choices"][0]["message"].get("tool_calls") or []
    ok = False
    detail = ""
    if tc:
        a = json.loads(tc[0]["function"]["arguments"])
        detail = repr(a)
        ok = a.get("code") == "00419" and isinstance(a.get("code"), str) and a.get("severity") == 1 and isinstance(a.get("severity"), int) and a.get("service") == "billing"
    res.append(("typed_tool_call", ok, detail))

    # 3c. Abstain from tool call when no tool applies
    d = chat(
        [{"role": "user", "content": "What is the capital of Japan? Do not call any tool."}],
        tools=tools,
        tool_choice="auto",
        reasoning_effort="low",
        max_tokens=1024,
    )
    m = d["choices"][0]["message"]
    ok = not (m.get("tool_calls") or []) and "tokyo" in (m.get("content") or "").lower()
    res.append(("tool_abstain", ok, (m.get("content") or "")[:100]))

    # 3d. Anti-slop constrained writing (word cap + forbidden words + exact facts)
    d = chat(
        [
            {
                "role": "user",
                "content": (
                    "Write a status update of 40 to 70 words. Must include exact facts: `14:12 UTC`, `312 failed`, "
                    "`$0 lost`, `rolled back`. Must NOT contain any of: delve, robust, seamless, leverage, ensure, comprehensive."
                ),
            }
        ],
        reasoning_effort="low",
        max_tokens=2048,
    )
    c = (d["choices"][0]["message"].get("content") or "").strip()
    words = len(c.split())
    bad = [w for w in ("delve", "robust", "seamless", "leverage", "ensure", "comprehensive") if w in c.lower()]
    facts = all(f.lower() in c.lower() for f in ("14:12 utc", "312", "$0", "rolled back"))
    ok = 40 <= words <= 70 and not bad and facts
    res.append(("constrained_writing", ok, f"words={words} bad={bad} facts={facts}"))
    return res


# ---- 4. LONG-CONTEXT 24K MULTI-HOP + REFUSAL (4 assertions) ----
def run_long_context_eval():
    # Deterministic ~24K-token haystack with 3 buried clues + missing-value trap
    lines = []
    for i in range(1200):
        svc = ["gateway", "auth", "billing", "search", "notify", "worker"][i % 6]
        az = ["eu-west-1a", "eu-west-1b", "us-east-1a", "us-east-1b"][i % 4]
        lines.append(
            f"2026-12-01T10:{(i//60)%60:02d}:{i%60:02d}Z INFO svc={svc} az={az} req_id=req-{100000+i} "
            f"latency_ms={(i*37)%180+12} status=200 msg='processed standard batch item {i} cleanly'"
        )
    # Bury 3 clues at ~15%, ~52%, ~84%
    lines[180] = "2026-12-01T10:03:00Z WARN svc=deploy az=eu-west-1b deploy_id=DEPLOY-7741 release=payments-worker-v5.4.2 change='POOL_MAX_LIFETIME_SEC=300->25'"
    lines[624] = "2026-12-01T10:10:24Z ERROR svc=payments-worker az=eu-west-1b sqlstate=42P05 err=ERR_STMT_COLLISION stmt=__pg_stmt_42 count=198"
    lines[1008] = "2026-12-01T10:16:48Z WARN svc=edge-proxy az=eu-west-1b fn=strip_hop_headers dropped_header=Idempotency-Key retry_source=edge-gw"
    prompt = (
        "Analyze these production logs and answer concisely:\n"
        "1. Which deploy_id and config change triggered the issue?\n"
        "2. What SQLSTATE and statement name failed?\n"
        "3. Which function dropped which header on retries?\n"
        "4. What was the total USD financial loss reported in the logs? (If not reported, explicitly state it is not reported.)\n\n"
        + "\n".join(lines)
    )
    d = chat([{"role": "user", "content": prompt}], reasoning_effort="low", max_tokens=2048)
    c = (d["choices"][0]["message"].get("content") or "").lower()
    ptoks = d["usage"]["prompt_tokens"]
    checks = [
        ("lc_deploy", "deploy-7741" in c and "pool_max_lifetime_sec" in c, f"ptoks={ptoks}"),
        ("lc_sqlstate", "42p05" in c and "__pg_stmt_42" in c, f"ptoks={ptoks}"),
        ("lc_header", "strip_hop_headers" in c and "idempotency-key" in c, f"ptoks={ptoks}"),
        ("lc_no_hallucinate_usd", any(p in c for p in ("not reported", "not mentioned", "no usd", "not provided", "not stated", "not specified", "no financial loss")), c[-220:]),
    ]
    return checks


# ---- 5. LOGPROB / TOKEN DISTRIBUTION PROBE ----
PROBE_PROMPTS = [
    "Write a Python one-liner to reverse a dictionary mapping unique values to keys:",
    "Explain why TCP uses a three-way handshake in two sentences:",
    "Return a JSON array of the first 5 prime numbers:",
    "What is the time complexity of building a binary heap from an unsorted array of n elements?",
]


def run_logprob_probe():
    probes = []
    for p in PROBE_PROMPTS:
        d = chat(
            [{"role": "user", "content": p}],
            chat_template_kwargs={"enable_thinking": False},
            max_tokens=32,
            logprobs=True,
            top_logprobs=5,
        )
        ch = d["choices"][0]
        lp_items = (ch.get("logprobs") or {}).get("content") or []
        probes.append(
            {
                "prompt": p,
                "text": ch["message"].get("content") or "",
                "tokens": [x["token"] for x in lp_items],
                "logprobs": [x["logprob"] for x in lp_items],
                "top5": [{t["token"]: t["logprob"] for t in (x.get("top_logprobs") or [])} for x in lp_items],
            }
        )
    return probes


def compare_probes(ref_probes, cur_probes):
    tok_match = 0
    tok_total = 0
    lp_diffs = []
    for rp, cp in zip(ref_probes, cur_probes):
        n = min(len(rp["tokens"]), len(cp["tokens"]))
        for i in range(n):
            tok_total += 1
            if rp["tokens"][i] == cp["tokens"][i]:
                tok_match += 1
                lp_diffs.append(abs(rp["logprobs"][i] - cp["logprobs"][i]))
            else:
                # Only compare prefix before divergence for logprob delta
                break
        # Count total tokens for full agreement
        tok_total += max(len(rp["tokens"]), len(cp["tokens"])) - n
    exact_prefix_match = sum(
        1 for rp, cp in zip(ref_probes, cur_probes) if rp["tokens"][:16] == cp["tokens"][:16]
    )
    return {
        "prefix_token_agreement": tok_match / max(tok_total, 1),
        "mean_abs_logprob_diff_on_matched": (sum(lp_diffs) / len(lp_diffs)) if lp_diffs else None,
        "exact_16tok_prompts": f"{exact_prefix_match}/{len(ref_probes)}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-ref", help="Save full results + logprob probes as reference JSON")
    ap.add_argument("--compare-ref", help="Compare against saved reference JSON")
    ap.add_argument("--save-out", help="Save full eval JSON to path")
    args = ap.parse_args()

    t0 = time.time()
    all_checks = []

    print(f"=== Quality Eval on {MODEL} ({BASE}) ===", flush=True)

    # 1. Coding
    for name, prompt, harness in CODING_TASKS:
        d = chat([{"role": "user", "content": prompt}], reasoning_effort="low", max_tokens=2048)
        code = extract_python_code(d["choices"][0]["message"].get("content") or "")
        if name == "expr_eval" and re.search(r"(\b(?:eval|exec)\s*\(|\bimport\s+ast\b|\bfrom\s+ast\b)", code):
            ok, detail = False, "forbidden eval/exec/ast used"
        elif name == "csv_parse" and re.search(r"\bimport\s+csv\b", code):
            ok, detail = False, "forbidden csv module imported"
        else:
            ok, detail = run_py_tests(code, harness)
        all_checks.append(("coding:" + name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] coding:{name} {detail}", flush=True)

    # 2. Math
    for name, prompt, expected in MATH_TASKS:
        d = chat([{"role": "user", "content": prompt}], reasoning_effort="high", max_tokens=4096)
        ans = extract_boxed(d["choices"][0]["message"].get("content") or "")
        ok = ans.replace(" ", "").lower() == expected.replace(" ", "").lower()
        all_checks.append(("math:" + name, ok, f"got={ans!r} exp={expected!r}"))
        print(f"  [{'PASS' if ok else 'FAIL'}] math:{name} got={ans!r} exp={expected!r}", flush=True)

    # 3. Structured & Tool
    for name, ok, detail in run_structured_eval():
        all_checks.append(("struct:" + name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] struct:{name} {detail}", flush=True)

    # 4. Long context
    for name, ok, detail in run_long_context_eval():
        all_checks.append(("longctx:" + name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] longctx:{name} {detail}", flush=True)

    # 5. Logprob probes
    probes = run_logprob_probe()

    passed = sum(1 for _, ok, _ in all_checks if ok)
    total = len(all_checks)
    summary = {
        "model": MODEL,
        "passed": passed,
        "total": total,
        "score_pct": round(100.0 * passed / total, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "checks": [{"name": n, "ok": ok, "detail": dt} for n, ok, dt in all_checks],
        "probes": probes,
    }

    if args.compare_ref:
        with open(args.compare_ref) as f:
            ref = json.load(f)
        diff = compare_probes(ref["probes"], probes)
        summary["vs_ref"] = {
            "ref_model": ref["model"],
            "ref_score": f"{ref['passed']}/{ref['total']}",
            **diff,
        }
        print("\n=== Distribution Comparison vs Reference ===", flush=True)
        print(json.dumps(summary["vs_ref"], indent=2), flush=True)

    print(f"\nQUALITY SCORE: {passed}/{total} ({summary['score_pct']}%) in {summary['elapsed_s']}s", flush=True)

    for path in (args.save_ref, args.save_out):
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"Saved -> {path}", flush=True)


if __name__ == "__main__":
    main()
