#!/usr/bin/env python3
"""
Core experiment: does the *batch size* change the output for the SAME prompt?

We replicate one prompt to several batch sizes. Nothing about the math changes --
the GEMM/attention/norm kernels just see a different M = batch x tokens dimension,
which can make them dispatch a different kernel with a different floating-point
reduction order. We then check whether the generated token sequences are bit-identical.

Run it twice:
    python repro_offline.py ...                         # baseline (nondeterministic)
    VLLM_BATCH_INVARIANT=1 python repro_offline.py ...  # deterministic

IMPORTANT: VLLM_BATCH_INVARIANT must be set in the environment BEFORE vllm is imported.
"""
import argparse
import hashlib
import json
import os

# Read the flag at import time, before importing vllm.
BATCH_INVARIANT = os.environ.get("VLLM_BATCH_INVARIANT", "0")

from vllm import LLM, SamplingParams  # noqa: E402


def short_hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def first_divergence(ref, other):
    """Index of the first differing token, or the length of the shorter list."""
    for i, (a, b) in enumerate(zip(ref, other)):
        if a != b:
            return i
    return min(len(ref), len(other))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--prompt", default="Tell me about Richard Feynman.")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-sizes", default="1,2,8,32,128",
                    help="comma-separated batch sizes to compare")
    ap.add_argument("--out", default="results/offline_results.json")
    args = ap.parse_args()

    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    sampling = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    # enforce_eager (no CUDA graphs) + no prefix caching = strict, shape-by-shape execution.
    llm = LLM(model=args.model, enforce_eager=True, enable_prefix_caching=False)

    print(f"\nVLLM_BATCH_INVARIANT={BATCH_INVARIANT}  model={args.model}  "
          f"temp={args.temperature}  seed={args.seed}\n")

    results = {}
    for bs in batch_sizes:
        prompts = [args.prompt] * bs
        outs = llm.generate(prompts, sampling)
        # Take the first sequence as the "target". For identical prompts every
        # sequence in the batch is identical anyway; what we care about is whether
        # the target changes ACROSS batch sizes.
        text = outs[0].outputs[0].text
        token_ids = list(outs[0].outputs[0].token_ids)
        results[bs] = {"hash": short_hash(text), "token_ids": token_ids, "text": text}
        print(f"batch_size={bs:>5}  hash={results[bs]['hash']}  tokens={len(token_ids)}")

    ref_bs = batch_sizes[0]
    ref = results[ref_bs]["token_ids"]
    print(f"\n--- token-sequence comparison vs batch_size={ref_bs} ---")
    all_match = True
    for bs in batch_sizes:
        tids = results[bs]["token_ids"]
        if tids == ref:
            print(f"batch_size={bs:>5}: IDENTICAL")
        else:
            all_match = False
            idx = first_divergence(ref, tids)
            print(f"batch_size={bs:>5}: DIVERGES at token index {idx}")

    verdict = "ALL IDENTICAL  ✅" if all_match else "NONDETERMINISTIC  ❌"
    print(f"\nVLLM_BATCH_INVARIANT={BATCH_INVARIANT}  ->  {verdict}\n")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {
                "batch_invariant": BATCH_INVARIANT,
                "model": args.model,
                "temperature": args.temperature,
                "seed": args.seed,
                "all_identical": all_match,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
