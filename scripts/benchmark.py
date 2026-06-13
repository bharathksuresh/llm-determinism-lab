#!/usr/bin/env python3
"""
Config benchmark: consistency vs speed vs cost for the SAME model under different
matmul/kernel regimes -- the "quasi-consistency, one with an optimized matmul algo"
comparison.

It runs each config in a FRESH subprocess (because VLLM_BATCH_INVARIANT must be set
before vllm is imported), collects throughput + reproducibility, compares each
config's greedy output against the deterministic config as the gold reference, and
computes $ / 1M output tokens from a GPU hourly price.

Configs (all under "reproducibility desired"):
  deterministic : VLLM_BATCH_INVARIANT=1  -> fixed reduction order, no split-K (gold, slow)
  optimized     : VLLM_BATCH_INVARIANT=0  -> stock cuBLAS kernels: shape-adaptive tiling,
                                             split-K, etc. (fast, reproducibility NOT guaranteed)

Usage (on the GPU box):
    python scripts/benchmark.py --model Qwen/Qwen3-8B --price-per-hour 0.34

Add a TF32 variant by hand (see BENCHMARK.md) for an even-faster / less-consistent point.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "results")

CONFIGS = {
    "deterministic": {
        "env": {"VLLM_BATCH_INVARIANT": "1"},
        "desc": "batch-invariant kernels (fixed reduction order, no split-K)",
    },
    "optimized": {
        "env": {"VLLM_BATCH_INVARIANT": "0"},
        "desc": "stock optimized kernels (shape-adaptive tiling, split-K)",
    },
}


def run(script, env_extra, extra_args):
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [sys.executable, os.path.join(HERE, script)] + extra_args
    print(f"\n>>> [{env_extra}] {' '.join(cmd)}")
    subprocess.run(cmd, env=env, check=True)


def load(path):
    with open(path) as f:
        return json.load(f)


def first_divergence(ref, other):
    for i, (a, b) in enumerate(zip(ref, other)):
        if a != b:
            return i
    return None if list(ref) == list(other) else min(len(ref), len(other))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--num-prompts", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--price-per-hour", type=float, default=0.34,
                    help="GPU $/hr for the cost column (default ~RTX 4090)")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    # 1) run each config (throughput + reproducibility sweep)
    for name, cfg in CONFIGS.items():
        run("bench.py", cfg["env"], [
            "--model", args.model,
            "--num-prompts", str(args.num_prompts),
            "--max-tokens", str(args.max_tokens),
            "--out", os.path.join(RESULTS, f"bench_{name}.json"),
        ])
        run("repro_offline.py", cfg["env"], [
            "--model", args.model,
            "--batch-sizes", args.batch_sizes,
            "--temperature", "0",
            "--out", os.path.join(RESULTS, f"repro_{name}.json"),
        ])

    # 2) gold reference = deterministic config at batch_size = first
    ref_bs = args.batch_sizes.split(",")[0]
    gold = load(os.path.join(RESULTS, "repro_deterministic.json"))
    gold_tokens = gold["results"][ref_bs]["token_ids"]

    # 3) assemble comparison
    rows = []
    for name in CONFIGS:
        b = load(os.path.join(RESULTS, f"bench_{name}.json"))
        r = load(os.path.join(RESULTS, f"repro_{name}.json"))
        tok_s = b["throughput_tok_s"]
        cost_per_1m = args.price_per_hour * 1e6 / (tok_s * 3600.0)
        cfg_tokens = r["results"][ref_bs]["token_ids"]
        div = first_divergence(gold_tokens, cfg_tokens)
        rows.append({
            "config": name,
            "self_batch_invariant": r["all_identical"],
            "div_vs_gold": ("same" if div is None else f"tok {div}"),
            "throughput_tok_s": round(tok_s, 1),
            "cost_per_1m_tokens_usd": round(cost_per_1m, 4),
        })

    det_tok_s = next(x["throughput_tok_s"] for x in rows if x["config"] == "deterministic")
    for x in rows:
        x["speedup_vs_det"] = round(x["throughput_tok_s"] / det_tok_s, 2)

    # 4) print + write markdown/CSV
    hdr = ["config", "self_batch_invariant", "div_vs_gold",
           "throughput_tok_s", "speedup_vs_det", "cost_per_1m_tokens_usd"]
    print("\n\n================ BENCHMARK SUMMARY ================")
    print(f"model={args.model}   GPU=${args.price_per_hour}/hr\n")
    widths = {h: max(len(h), *(len(str(r[h])) for r in rows)) for h in hdr}
    print("  ".join(h.ljust(widths[h]) for h in hdr))
    print("  ".join("-" * widths[h] for h in hdr))
    for r in rows:
        print("  ".join(str(r[h]).ljust(widths[h]) for h in hdr))
    print("==================================================\n")

    md = os.path.join(RESULTS, "benchmark_summary.md")
    with open(md, "w") as f:
        f.write(f"# Benchmark summary\n\nmodel `{args.model}`, GPU ${args.price_per_hour}/hr\n\n")
        f.write("| " + " | ".join(hdr) + " |\n")
        f.write("|" + "|".join(["---"] * len(hdr)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[h]) for h in hdr) + " |\n")
    csv = os.path.join(RESULTS, "benchmark_summary.csv")
    with open(csv, "w") as f:
        f.write(",".join(hdr) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) for h in hdr) + "\n")
    print(f"wrote {md}\nwrote {csv}")


if __name__ == "__main__":
    main()
