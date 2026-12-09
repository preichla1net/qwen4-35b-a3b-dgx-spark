# Qwen4-35B-A3B on a Single NVIDIA DGX Spark (GB10)

Production deployment recipe, SM 12.1 (GB10) optimizations, benchmarks, and OpenCode integration for serving **Qwen4-35B-A3B** on a single **NVIDIA DGX Spark** (GB10 Blackwell, SM 12.1, 48 SMs, 24 MB L2, 121.7 GiB unified LPDDR5X @ 273 GB/s).

**Headline throughput (measured on a single NVIDIA DGX Spark):**
- **~101–102 tok/s** mean non-thinking decode (`133–135 tok/s` peak on code/structured generation) — **3.1× faster** than stock no-spec FP8 (`32.5 tok/s`) and **2.4× faster** than official cookbook MTP-3 (`42.8 tok/s` SGLang / `42.2 tok/s` vLLM)
- **84–100 tok/s** single-stream coding (`reasoning_effort=low`), **79–85 tok/s** (`reasoning_effort=high`), **0.08–0.12s TTFT**
- **163–168 tok/s** aggregate at `c=4` (**50 tok/s** per request), **226–242 tok/s** aggregate at `c=8`
- **75–83 tok/s** sustained decode at **18K–154K context** (`3,331–4,102 tok/s` prefill, **99.55%** multi-turn Radix+Mamba prefix cache hit -> `0.30s` turn-2 latency)
- **~989K–1M tokens** of **100% lossless BF16 KV cache** resident on GPU (`23 GiB` host RAM free above `mem-watchdog`'s 3 GiB floor)
- **Quality gate:** `10/10` on `tests/api_test.py` (reasoning separation, `off/low/high/xhigh` effort, parallel & strict-typed tool calls, streaming, vision) and **95.45% greedy prefix token agreement / `0.0265` mean `|Δlogprob|`** vs the `Qwen/Qwen4-35B-A3B-FP8` BF16-KV reference (`19/20` semantic parity, `4/4` on 77K multi-hop long-context recall & refusal).

---

## Architecture & Winning Stack

| Component | Production Choice | Why |
|---|---|---|
| **Serving Engine** | `lmsysorg/sglang:qwen4` (pinned digest) | Supports DFlash2 + SM121 Marlin NVFP4 + unified Radix/Mamba cache; **2.4× faster** than `vllm/vllm-openai:qwen4` (which lacks DFlash2 and fails NVFP4 KV on SM12x without `cake_qsa_nvfp4`). |
| **Target Checkpoint** | `RadixArk/Qwen4-35B-A3B-NVFP4` | Only the 256 routed MoE experts are NVFP4 (Marlin W4A16, BF16 activations); all 30 GDN layers, 10 QSA layers, 80 HC layers, 40 shared experts, routers, `lm_head`, and vision tower remain **BF16**, and PLE stays **FP8** on GPU (`--no-ple-offload-embedding`). Beats `flashinfer_cutlass` W4A4 by **+5–15%**. |
| **KV Cache** | **Lossless `bfloat16`** (`~989K` tokens at `MEM_FRACTION=0.74`) | Qwen4's 10 QSA layers cost only **20.0 KiB/tok** in BF16 (`~20 GB` for 1M tokens) + fixed `31.5 MB/req` GDN state — no reason to quantize KV. |
| **Speculative Decoding** | `RadixArk/Qwen4-35B-A3B-Dflash2` (block size 8) + `SGLANG_QWEN4_NVFP4_DRAFT=1` | Parallel block-diffusion drafter (`AL ≈ 3.8–5.4`) + our **100% lossless** draft-only W4A16 NVFP4 quantization via FlashInfer CuTe-DSL (`patches/dflash.py`, `patches/dflash_worker_v2.py`), saving `~5.6 ms/step` while leaving target verification untouched. |
| **Draft KV Ring** | `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` + `--speculative-draft-attention-backend fa4` | Shrinks DFlash2 draft KV pool from `1.52+ GB` to `0.22 GB` (`47,936` rows), freeing memory for target BF16 KV. |
| **CPU Affinity** | `cpuset: "5-9,15-19"` | Pins SGLang host threads to DGX Spark's 10 **Cortex-X925 @ 3.9 GHz** cores (avoiding 2.8 GHz Cortex-A725 cores). |

### Optional 100% Lossless FP8 Mode

If you want strictly 100% lossless FP8 target weights instead of NVFP4 MoE, set two lines in `.env` and restart:

```env
MODEL_PATH=Qwen/Qwen4-35B-A3B-FP8
MEM_FRACTION=0.65
```

Our autotuned GB10 Triton FP8 MoE configs (`patches/moe_configs/`, mounted via `SGLANG_MOE_CONFIG_DIR=/patches/moe_configs`) activate automatically in FP8 mode, delivering **88.6 tok/s** (`t0/off`, peak `122 tok/s`), **85.1 tok/s** (`single low`), and **334K** lossless BF16 KV tokens.

---

## Optimization Progression on GB10

| Stage | Config (`cpuset: 5-9,15-19`, BF16 KV) | `t0/off` | `t1/low` | `t1/high` | `c=4` agg | Notes |
|---|---|---:|---:|---:|---:|---|
| Baseline | SGLang FP8, no spec | 32.5 | 31.1 | 31.2 | 93.0 | Reference quality baseline |
| vLLM | `vllm/vllm-openai:qwen4`, FP8 + MTP-3 | 42.2 | 37.2 | 37.8 | 79.8 | 128K ctx; NVFP4 KV fails on SM12x |
| SGLang MTP-3 | SGLang FP8 + `NEXTN 3/1/4` (cookbook) | 42.8 | 40.9 | 38.8 | 86.7 | 131K KV pool |
| SGLang MTP-2 | SGLang FP8 + `NEXTN 2/1/3` (tuned) | 49.4 | 41.3 | 45.0 | 108.1 | +15–25% over cookbook MTP |
| Lossless DFlash2 | SGLang FP8 + stock BF16 DFlash2 | 76.7 | 60.2 | 61.9 | 110.4 | 51.4 ms/step (hits BF16 floor) |
| + NVFP4 Draft | + `SGLANG_QWEN4_NVFP4_DRAFT=1` | 83.4 | 69.4 | 69.1 | 109.7 | 100% lossless; -4.6 ms/step |
| **Phase 2 Lossless** | + GB10 Triton MoE configs + FA4 KV Ring | **88.6** | **66.5** | **66.6** | **112.9** | **+173% vs baseline**, 46.0 ms/step |
| **Phase 3 Winner** | **NVFP4 Marlin W4A16 + DFlash2 NVFP4 Draft + FA4 KV Ring** | **100.7–102.1** | **78.5–84.1** | **72.7–79.0** | **127.5–137.6** | **38.7 ms/step (~97% GB10 BW wall!), ~989K BF16 KV** |

*Rejected candidates (measured & discarded):*
- `--moe-runner-backend flashinfer_cutlass` (W4A4 NVFP4): `-5%` to `-15%` slower than Marlin W4A16 (`97.5 / 75.1 / 68.7`), fewer KV slots (`720K`, 15 req slots).
- `SGLANG_QWEN4_SM121_QSA=1` (SM121 split-KV QSA decode kernel): fast at `B=1`, regressed `-5%` to `-22%` under DFlash2 `B=8`/`B=32` verify and prefill.
- K31/GB200 `SGLANG_OPT_DFLASH_*` flags (e.g., `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1`): regressed `-5.6%` deterministic greedy (`102.1 -> 96.4 tok/s`) by evicting target weights from GB10's 24 MB L2.

See [SESSION-REPORT.md](SESSION-REPORT.md) for the full architectural study, bandwidth-floor derivations, kernel microbenchmarks, and quality evaluation logs.

---

## Quick Start

```bash
cp .env.example .env
# Edit .env: HOST=127.0.0.1 (local-only), 100.x.y.z (tailnet IP only), or 0.0.0.0 (LAN + tailnet; the API is unauthenticated — see "Fleet Access & Exposure")
docker compose up -d
```

First startup downloads weights (if `HF_HUB_OFFLINE=0`) and runs one-time FlashInfer autotuning (~10 min cold; ~5 min on subsequent restarts with `~/.cache/sglang` persisted).

### Systemd User Services (Auto-Start on Boot + Watchdogs)

Two user units keep the stack alive across reboots and protect the host. Linger must be enabled (`loginctl show-user $USER | grep Linger` → `yes`; enable with `loginctl enable-linger $USER` if needed):

```bash
# 1. Boot service: waits for docker (up to 5 min), then `docker compose up -d`
#    — an idempotent no-op when the container already runs with the current .env
cp systemd/qwen4-35b-a3b.service ~/.config/systemd/user/
#    adjust WorkingDirectory to your clone path (shipped file assumes /home/admin/qwen4-spark)
systemctl --user daemon-reload
systemctl --user enable --now qwen4-35b-a3b.service

# 2. Watchdog: memory-kill + health-restart guard for the container
cp systemd/mem-watchdog.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now mem-watchdog.service
```

`systemd/mem-watchdog.sh` runs two guards (every knob is an env var; `WATCHDOG_DRY_RUN=1` exercises the decision logic without acting):
- **Memory:** kills the container when `MemAvailable` < 3072 MiB for 3 consecutive seconds — it stays stopped on purpose while the host is under pressure; recover with `systemctl --user restart qwen4-35b-a3b`.
- **Health:** `docker restart`s the container after 6 consecutive failed `/health` probes (5 s cadence), with a 600 s uptime grace so it never fights a legitimate model load, and a cap of 3 restarts per 30 min — on exhaustion it logs `GIVE-UP … HUMAN INTERVENTION needed` and cools down instead of restart-looping.

⚠️ `systemctl --user stop qwen4-35b-a3b` stops the LLM server by design (`ExecStop = docker compose down`).

### Fleet Access & Exposure

The API is **unauthenticated** — anyone who can reach the port can use the GPU. This deployment runs `HOST=0.0.0.0` (tailnet **and** LAN reachable) as a deliberate choice; tailnet-only binding / ufw hardening was considered and declined. Guidelines for your own deployment:

- Tailnet clients use `http://<tailscale-ip>:8000/v1` (`tailscale ip -4` to find it; MagicDNS `<host>.<tailnet>.ts.net` works too). Verify the full path with `python3 -I tests/api_test.py http://<tailscale-ip>:8000/v1`.
- If the Spark's LAN address comes from DHCP, prefer Tailscale addresses in client configs (or add a router DHCP reservation) so clients survive IP changes.
- `spark-miesb.local`-style mDNS names are unreliable on Windows — don't build client configs on them.

### OpenCode Integration

Copy [examples/opencode.json](examples/opencode.json) to `~/.config/opencode/opencode.json` (or merge the `providers.qwen4` block into an existing config, pointing `baseURL` at `http://<tailscale-host>:8000/v1`).

Configured OpenCode variants map directly to Qwen4's native `reasoning_effort` levels:
- `off`: Non-thinking fast mode (`reasoning_effort="off"`, `temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`)
- `low`: Light reasoning (`reasoning_effort="low"`)
- `medium` / `high`: Balanced default reasoning (`reasoning_effort="high"`)
- `max`: Deep reasoning (`reasoning_effort="xhigh"`)

---

## Verification & Benchmarks

All scripts use Python stdlib only (`python3 -I`):

```bash
export QWEN4_BASE_URL=http://127.0.0.1:8000   # or http://<tailscale-host>:8000

# 10-check API smoke test (models, reasoning separation, effort scaling, tools, streaming, vision)
python3 -I tests/api_test.py

# Quick decode benchmark (t0/off, t1/low, t1/high, c=4)
python3 -I tests/bench_quick.py

# Full coding, concurrency, and long-context suite
python3 -I tests/bench.py single
python3 -I tests/bench.py conc 1,2,4,8 1024
python3 -I tests/bench.py long 16000,64000,128000

# 20-task deterministic quality gate + logprob parity vs FP8 reference
python3 -I tests/eval_quality.py --compare-ref results/ref_fp8_bf16kv.json
```

### Nightly Regression Watch

`nightly_bench.sh` runs the canonical `bench.py single`, then **contention-audits** the measurement window from the server log (per-minute `#running-req` must stay at 1 — any concurrent client, including the agent's own turns, shares the GPU and can halve single-stream numbers), appends `results/nightly_trend.csv` + `results/nightly_latest.txt`, and prints an `ALERT` line **only** when something is wrong: low < 95 or high < 75 tok/s, a contended window, or an unhealthy server. Healthy nights are silent (empty stdout). Schedule it with anything that runs shell on a timer — e.g. crontab `30 3 * * * /path/to/repo/nightly_bench.sh`, or a Hermes cron job with `no_agent=true` (script-only: zero LLM involvement during measurement).

---

## Repository Layout

- `docker-compose.yml` — Pinned `lmsysorg/sglang:qwen4` production service
- `.env.example` — Host/port/model/memory defaults (copy to `.env`, gitignored)
- `patches/dflash.py`, `patches/dflash_worker_v2.py` — Strictly lossless draft-only W4A16 NVFP4 quantization (`SGLANG_QWEN4_NVFP4_DRAFT=1`)
- `patches/moe_configs/` — Autotuned GB10 (SM 12.1) Triton 3.8.0 FP8 MoE block configs (`E=256, N=512`)
- `tests/` — Reproducible `api_test.py`, `bench_quick.py`, `bench.py`, `eval_quality.py`
- `results/` — Saved quality reference (`ref_fp8_bf16kv.json`) and NVFP4 eval (`eval_nvfp4_marlin.json`)
- `examples/opencode.json` — OpenCode provider + variant configuration
- `systemd/qwen4-35b-a3b.service` (+ `.service.example`) — boot-time auto-start user unit (concrete install + placeholder template)
- `systemd/mem-watchdog.sh`, `systemd/mem-watchdog.service` — memory-kill + health-restart watchdog for the container
- `nightly_bench.sh` — nightly canonical bench with contention audit, CSV trend, threshold alerts
- `SESSION-REPORT.md` — Complete engineering report & experiment log
- `LICENSE`, `NOTICE` — Apache-2.0 license and upstream patch attribution
