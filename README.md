# Deterministic LLM Lab

A hands-on experiment to **measure where LLM nondeterminism comes from**, prove which knobs remove it, and quantify what determinism costs in throughput and dollars.

The thesis being tested: two same-prompt requests can produce different outputs for **two independent reasons**, and you need to kill *both* to get bit-identical results.

| Source | What it is | How to kill it | Is it actually random? |
|---|---|---|---|
| **Sampling** | Drawing a token from the probability distribution | `temperature=0` **or** fix the `seed` | Yes — a seeded PRNG |
| **Batch-dependent reductions** | Batch size changes the GEMM/attention/norm tensor shapes → a different kernel with a different floating-point reduction order is dispatched → different rounding | Batch-invariant kernels (`VLLM_BATCH_INVARIANT=1`) | No — deterministic arithmetic whose *schedule* depends on uncontrolled concurrent load |

The second one is the interesting, counterintuitive part. At `temperature=0` the model is greedy, yet the same prompt can still drift because **other concurrent users change your batch size**, which changes which kernel runs, which changes the order floating-point numbers get summed in (FP addition is non-associative, so order changes the last bits, which can flip a near-tied token and cascade).

---

## What you'll produce

1. **Proof of nondeterminism** — the same prompt at `temperature=0` yielding different token sequences purely as a function of batch size.
2. **Proof it's fixable** — flipping batch invariance on and watching every run become bit-identical, plus the exact token index where divergence first appears in the baseline.
3. **The cost** — throughput (tokens/s) with vs. without determinism, and a dollar cost per run.

---

## Hardware requirements

Batch-invariant kernels in vLLM require an **NVIDIA GPU with compute capability ≥ 8.0** (Ampere or newer). V100 (7.0) and T4 (7.5) will **not** work.

| Model (bf16) | Min VRAM | Good GPU choices |
|---|---|---|
| `Qwen/Qwen3-1.7B` (cheap smoke test) | ~6 GB | RTX 4090, A5000, L4 |
| `Qwen/Qwen3-8B` *(verified by vLLM)* | ~20 GB (24 GB card) | RTX 4090, A5000, L40S, A100 |
| `meta-llama/Llama-3.1-8B-Instruct` *(your stated target; gated on HF)* | ~20 GB | same as above |

> **Model note:** vLLM officially lists batch invariance as *tested and verified* on the **Qwen3** and **DeepSeek** families. Llama-3.1-8B appears in vLLM's own example snippet and should work, but it's gated (you must accept Meta's license on Hugging Face and pass an `HF_TOKEN`). **Recommendation: develop against `Qwen3-1.7B` for fast/cheap iteration, then run the headline experiment on `Qwen3-8B` (friction-free) and/or `Llama-3.1-8B` (your target).**

---

## Cost (rough, on-demand, early 2026 — verify live, prices vary ~10x across providers)

| GPU | VRAM | ~$/hr (cheapest tier) | Fits 8B? |
|---|---|---|---|
| RTX A5000 | 24 GB | ~$0.27 | yes |
| RTX 4090 | 24 GB | ~$0.34–0.69 | yes |
| L40S | 48 GB | ~$0.79 | yes (roomy) |
| A100 80GB | 80 GB | ~$1.19–1.99 | yes (roomy) |
| H100 80GB | 80 GB | ~$1.99–3.29 | yes (fast) |

**Estimated total spend for the whole study: a few dollars.** One full experiment pass (download model + batch-size sweep + benchmark) is ~15–30 min. On a 4090 at ~$0.34/hr that's ~$0.10–0.20 per pass; a full day of tinkering is single-digit dollars. Bill per-second and **terminate the pod when idle** — model download time is billed too.

Providers to consider: RunPod / Vast.ai (cheapest, marketplace), Lambda (clean fixed pricing), Modal (best DX, scale-to-zero). For a quick test, RunPod Community Cloud 4090 is the cost-effective default.

---

## Repo structure

```
llm-determinism-lab/
├── README.md                     # this file — the LLM-level experiments
├── BENCHMARK.md                  # consistency vs. optimized-matmul benchmark plan
├── LICENSE
├── .gitignore
├── requirements.txt              # full deps (vllm, openai, numpy)
├── requirements-cpu.txt          # laptop-only deps (just numpy)
├── scripts/
│   ├── repro_offline.py          # CORE: batch-size sensitivity, offline, no server
│   ├── bench.py                  # throughput/latency: deterministic vs not
│   ├── online_concurrency.py     # realistic: same prompt under concurrent load
│   ├── benchmark.py              # orchestrator: compares configs, writes summary table
│   └── matmul_numerics.py        # CPU-only: the numerical root causes (no GPU/LLM)
└── results/                      # JSON + summary outputs land here (gitignored)
```

Two ways in: the **GPU experiments** (this README + BENCHMARK.md) need a rented/local GPU and vLLM; the **CPU numerics lab** (`matmul_numerics.py`) runs on your laptop with just numpy and demonstrates the underlying causes.

---

## Setup

### Option A — Rent a GPU (recommended)

1. Spin up an **Ampere-or-newer** pod (e.g. RunPod "RTX 4090", PyTorch/CUDA template). SSH in.
2. ```bash
   git clone <your-repo-url> && cd deterministic-llm-lab
   pip install -r requirements.txt
   # Only if using the gated Llama model:
   # export HF_TOKEN=hf_xxx   &&   huggingface-cli login
   ```

### Option B — Local

Same steps, but you need a local NVIDIA GPU (cc ≥ 8.0) with recent CUDA drivers. Everything else is identical.

> **vLLM version:** batch invariance merged into vLLM in **late 2025**. After install, confirm the flag is recognized:
> ```bash
> python -c "import os; os.environ['VLLM_BATCH_INVARIANT']='1'; import vllm; print('vllm', vllm.__version__)"
> ```
> If you hit "unknown env var" behavior, upgrade: `pip install -U vllm`.

---

## The experiments

> Tip: start with `--model Qwen/Qwen3-1.7B` everywhere to validate the pipeline cheaply, then re-run with `Qwen/Qwen3-8B` (or Llama) for real numbers.

### Experiment 1 — Baseline: prove batch size changes the output (no determinism)

Generate the **same prompt** at `temperature=0`, replicated to several batch sizes, and compare the resulting token sequences. The kernel only "sees" a different `M = batch × tokens` dimension — nothing about the math changes — yet the output can drift.

```bash
python scripts/repro_offline.py \
  --model Qwen/Qwen3-8B \
  --batch-sizes 1,2,8,32,128 \
  --temperature 0 \
  --out results/exp1_baseline.json
```

**Expect:** at least one batch size DIVERGES from `batch_size=1`, and the script prints the **first token index** where it happens. (Thinking Machines' analogous run on Qwen3-235B at temp 0 produced ~80 distinct completions out of 1000, first diverging at token ~103.)

### Experiment 2 — Turn determinism ON and prove it's fixed

Identical command, one env var flipped:

```bash
VLLM_BATCH_INVARIANT=1 python scripts/repro_offline.py \
  --model Qwen/Qwen3-8B \
  --batch-sizes 1,2,8,32,128 \
  --temperature 0 \
  --out results/exp2_deterministic.json
```

**Expect:** every batch size reports `IDENTICAL` → `ALL IDENTICAL ✅`. Same shapes, but now a single fixed reduction order regardless of batch.

### Experiment 3 — Isolate the *sampling* source (temperature & seed)

Show the two sources are independent. With batch invariance ON, vary temperature and seed:

```bash
# temp 0  -> deterministic (greedy), seed irrelevant
VLLM_BATCH_INVARIANT=1 python scripts/repro_offline.py --temperature 0   --batch-sizes 1,8 --out results/exp3_t0.json
# temp 0.7 + FIXED seed -> still reproducible
VLLM_BATCH_INVARIANT=1 python scripts/repro_offline.py --temperature 0.7 --seed 42 --batch-sizes 1,8 --out results/exp3_t07_seeded.json
# temp 0.7, run twice with DIFFERENT seeds -> different (sampling randomness, as designed)
VLLM_BATCH_INVARIANT=1 python scripts/repro_offline.py --temperature 0.7 --seed 1 --batch-sizes 1 --out results/exp3_seedA.json
VLLM_BATCH_INVARIANT=1 python scripts/repro_offline.py --temperature 0.7 --seed 2 --batch-sizes 1 --out results/exp3_seedB.json
```

**Expect:** rows 1–2 reproducible; the two runs in row 3 differ from each other. Conclusion: batch invariance handles the *batch* source; temperature/seed handle the *sampling* source. Both must be pinned.

### Experiment 4 — The cost (throughput)

Benchmark the same workload with and without batch invariance:

```bash
python scripts/bench.py                          --model Qwen/Qwen3-8B --num-prompts 64 --max-tokens 256
VLLM_BATCH_INVARIANT=1 python scripts/bench.py   --model Qwen/Qwen3-8B --num-prompts 64 --max-tokens 256
```

**Expect:** the deterministic run is slower. Published reference points: ~63% slowdown on an isolated Llama-3.1-8B feed-forward GEMM (527 → 194 TFLOPS), and ~34–62% end-to-end overhead depending on engine/optimizations. Record your own delta = `(baseline_toks_s − deterministic_toks_s) / baseline_toks_s`.

### Experiment 5 (stretch) — Realistic online concurrency

Experiments 1–2 force batch size by replicating prompts. This one reproduces the *real-world* mechanism: the **same** prompt fired under varying concurrent load, where the server's dynamic batching decides the batch size for you.

Terminal 1 — baseline server:
```bash
vllm serve Qwen/Qwen3-8B --port 8000 --enforce-eager --no-enable-prefix-caching
```
Terminal 2:
```bash
python scripts/online_concurrency.py --model Qwen/Qwen3-8B --concurrencies 1,4,16,64 --trials 5
```
Then restart the server with `VLLM_BATCH_INVARIANT=1 vllm serve ...` and re-run.

**Expect:** baseline reports `❌ output depends on concurrent load` (>1 distinct target completion); deterministic reports `✅ deterministic` (exactly 1).

---

## Experiment matrix (fill this in)

| # | Batch-invariant | Temp | Seed | Batch sizes | Result (identical?) | First divergence tok | Throughput (tok/s) |
|---|---|---|---|---|---|---|---|
| 1 | off | 0 | 42 | 1,2,8,32,128 | | | |
| 2 | **on** | 0 | 42 | 1,2,8,32,128 | | | |
| 3a | on | 0 | — | 1,8 | | n/a | |
| 3b | on | 0.7 | 42 | 1,8 | | n/a | |
| 4 | off vs on | 0 | 42 | n/a | n/a | n/a | **Δ = ?** |
| 5 | off vs on | 0 | 42 | (load-driven) | | | |

---

## Gotchas & caveats

- **Determinism is environment-relative.** Bit-exactness only holds on the **same GPU architecture + same vLLM/driver/CUDA versions**. Move to a different GPU or upgrade the library and results can change again. Record `nvidia-smi`, `pip show vllm`, and CUDA version alongside results.
- **Set the env var BEFORE importing vllm.** The scripts read it at import time; exporting it after import does nothing.
- **Chunked prefill / CUDA graphs / prefix caching** can reintroduce scheduling-order effects even with deterministic kernels. The scripts use `enforce_eager=True` and disable prefix caching for the strict runs; keep those on when chasing bit-exactness.
- **Online mode only supports batch invariance** for reproducibility (you can't make scheduling deterministic the way offline `VLLM_ENABLE_V1_MULTIPROCESSING=0` does). That's why Exp 5 uses the flag, not a scheduling tweak.
- **Identical prompts + prefix caching** would let the server dedup/cache and mask the effect — that's why caching is disabled.
- **MoE models** add their own batch-dependent routing nondeterminism; stick to dense models (Qwen3 dense, Llama) for a clean first result.

---

## What "success" looks like

A single screenshot/table showing: **Exp 1 → divergence at token N; Exp 2 → ALL IDENTICAL; Exp 4 → deterministic is X% slower.** That triple is the whole story: nondeterminism is real, it's removable, and removal has a measurable price.

---

## CPU numerics lab (no GPU, no LLM — run this on your laptop first)

`scripts/matmul_numerics.py` demonstrates the *root causes* behind everything above, using only numpy. It runs in seconds and needs no model. Install `requirements-cpu.txt` and:

```bash
python scripts/matmul_numerics.py            # all five experiments
python scripts/matmul_numerics.py --only strassen
```

It covers: (1) **summation order** — the same numbers summed in different orders give different bits (the non-associativity at the root of it all); (2) **reduction split** — one matmul, two reduction schedules, different bits (the split-K effect on a CPU); (3) **precision sweep** — fp16 vs fp32 vs fp64 error; (4) **Strassen vs classical** — the asymptotically-faster algorithm has *worse* rounding and loses to BLAS on time; (5) **low-rank approximation** — when a matrix's spectrum decays, a rank-r factor reproduces the product to tiny error at a big FLOP saving (and does nothing for a flat/random spectrum). This is the algorithmic-approximation frontier in miniature.

## Benchmark: the price of consistency

See **[BENCHMARK.md](BENCHMARK.md)**. It compares the same model under "reproducibility desired" using two matmul regimes — `deterministic` (batch-invariant, fixed reduction order) vs `optimized` (stock cuBLAS with split-K and shape-adaptive tiling) — and reports self-consistency, **where the optimized output first diverges from the deterministic gold answer**, throughput, speedup, and **$ per 1M tokens**. One command:

```bash
python scripts/benchmark.py --model Qwen/Qwen3-8B --price-per-hour 0.34
```

## GPU matmul experiments (to build next)

The CPU lab shows the causes; these would show them on real hardware (need torch + the GPU box). Sketches for when you have time:

- **Batch-size sensitivity of a bare matmul** — `x@W` for one row vs. the same row inside a large batch; check bitwise equality. The whole LLM story distilled to a single GEMM.
- **TF32 toggle** — flip `torch.backends.cuda.matmul.allow_tf32` and watch fp32 matmul results shift.
- **Atomics nondeterminism** — `scatter_add` on CUDA uses `atomicAdd`; run twice for *different* bits, then `torch.use_deterministic_algorithms(True)` to stabilize. This is the genuine hardware-race nondeterminism, distinct from the batching effect.
- **Roofline / arithmetic intensity** — measure achieved TFLOPS vs. matrix shape; tall-skinny matmuls go memory-bound, proving FLOP count isn't the predictor of wall-clock time.

## Stretch goals / extensions

- **Engine comparison:** repeat Exp 1–4 on **SGLang** deterministic mode (`--enable-deterministic-inference`-style flag) and compare overhead — SGLang reports lower overhead (~34%) than the naive approach (~62%) thanks to CUDA-graph integration.
- **Quantization axis:** does fp8/int4 (another accuracy-for-speed trade) interact with determinism? Re-run with a quantized checkpoint.
- **Tensor-parallel axis:** does splitting across 2 GPUs change the reduction order / reproducibility? (There's recent work specifically on deterministic inference *across* TP sizes.)
- **Cheaper determinism:** prototype a verify-and-rollback scheme (cf. "LLM-42") that runs the fast nondeterministic path and only pays for determinism when a token actually diverges.
- **Cross-hardware:** run the *same* deterministic config on a 4090 and an A100 and confirm they disagree — making the "same hardware" caveat concrete.

---

## References

- Thinking Machines Lab — *Defeating Nondeterminism in LLM Inference* — https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- `batch_invariant_ops` library — https://github.com/thinking-machines-lab/batch_invariant_ops
- vLLM — Batch Invariance docs — https://docs.vllm.ai/en/latest/features/batch_invariance/
- vLLM — Reproducibility docs — https://docs.vllm.ai/en/latest/usage/reproducibility/
- SGLang deterministic inference — https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/
- *LLM-42: Enabling Determinism in LLM Inference with Verified Speculation* — https://arxiv.org/abs/2601.17768
