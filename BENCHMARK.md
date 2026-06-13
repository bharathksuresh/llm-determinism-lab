# Benchmark plan: consistency vs. an optimized matmul

**Question this answers:** if I run the same model twice with *reproducibility desired*, and one run uses the **stock optimized matmul kernels** while the other uses **batch-invariant (fixed-order) kernels**, what do I trade? Specifically: how much speed and money does the optimized version save, does it stay "quasi-consistent," and *where* does its output first diverge from the deterministic gold answer?

This sits on top of the [README](README.md) experiments and reuses their scripts.

## The configs (both want reproducibility; they differ in the matmul path)

| Config | Kernels | Reproducible? | Expected speed |
|---|---|---|---|
| `deterministic` | `VLLM_BATCH_INVARIANT=1` — single fixed reduction order, **no split-K**, no shape-adaptive tiling | Yes, bit-exact (same hw/version) | Slowest (the "gold" reference) |
| `optimized` | `VLLM_BATCH_INVARIANT=0` — stock cuBLAS: shape-adaptive tiling, **split-K**, fused kernels | **Not guaranteed** | Fastest |
| `optimized_tf32` *(manual)* | optimized **+ TF32** tensor-core fp32 path | No | Fastest fp32 |

The first two are switchable by one env var, so `scripts/benchmark.py` runs them automatically. The TF32 variant needs a one-line code change (below) — run it by hand for a third data point.

## What gets measured

For each config:
- **Self-consistency** — is the output bit-identical across batch sizes `1,8,32`? (the `all_identical` flag from `repro_offline.py`). The optimized config is expected to be `False`.
- **Divergence vs. gold** — does the config's greedy (temp 0) output match the *deterministic* config's output, and at which token does it first differ? This is the real "is quasi-consistency good enough?" number — a divergence at token 800 of 256-token outputs means "never diverged in practice"; a divergence at token 12 means the optimized path gives you a materially different answer.
- **Throughput** — output tokens/sec (`bench.py`).
- **Speedup** — throughput relative to `deterministic`.
- **Cost** — **$ per 1M output tokens** = `price_per_hour × 1e6 / (tok_s × 3600)`.

## Run it

On the GPU box (needs vLLM + the model; see README setup):

```bash
# smoke test on a tiny model first
python scripts/benchmark.py --model Qwen/Qwen3-1.7B --price-per-hour 0.34

# the real run
python scripts/benchmark.py --model Qwen/Qwen3-8B --num-prompts 64 --price-per-hour 0.34
```

Pass the actual hourly rate of whatever GPU you rented (`--price-per-hour`). Output prints a table and writes `results/benchmark_summary.md` and `.csv`.

### Optional TF32 third point

Temporarily add this near the top of `scripts/bench.py` and `scripts/repro_offline.py` (after `import`s, before building `LLM`):

```python
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```

Then run `bench.py` / `repro_offline.py` directly (with `VLLM_BATCH_INVARIANT=0`) and add the row to the table by hand. TF32 should be faster than full fp32 and diverge from gold *earlier* (fewer mantissa bits in the matmul accumulate).

## Results table (fill in)

| config | self-consistent? | divergence vs gold | tok/s | speedup | $/1M tokens |
|---|---|---|---|---|---|
| deterministic | yes | — (is the gold) | | 1.00x | |
| optimized | no (expected) | tok ? | | ?x | |
| optimized_tf32 | no | tok ? | | ?x | |

## How to read it

- If `optimized` diverges from gold only at a **late** token (or not at all within your `max_tokens`), then for casual/serving use the optimized path is effectively "quasi-consistent" and the determinism tax isn't worth paying.
- If it diverges **early**, the optimized path is giving you a genuinely different answer — which matters for reproducible evals, RL training, and debugging, where you'd pay the determinism cost.
- The `$/1M tokens` gap is the concrete price of reproducibility. Pair it with the published reference (~34–63% throughput overhead for batch-invariant kernels) — your number should land in that ballpark.

## The kernel-level companion

`scripts/benchmark.py` compares configs at the **whole-model** level. To see the *cause* at the **single-matmul** level — how reduction strategy, precision, Strassen, and low-rank each affect bit-reproducibility and error — run the CPU-only `scripts/matmul_numerics.py` (no GPU needed). Together they connect "the server gave a different answer" to "the GEMM summed its terms in a different order."

## Caveats

- Reproducibility (and therefore the `divergence vs gold` numbers) only holds on the **same GPU + same vLLM/CUDA versions**. Record `nvidia-smi` and `pip show vllm` next to your results.
- Keep `--num-prompts` identical across configs so throughput is comparable.
- Terminate the GPU pod when done — billing runs while it's up.
