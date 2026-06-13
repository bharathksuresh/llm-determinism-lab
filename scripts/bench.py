#!/usr/bin/env python3
"""
Throughput benchmark: how much does batch invariance cost?

Run twice and compare tokens/sec:
    python bench.py
    VLLM_BATCH_INVARIANT=1 python bench.py

Overhead = (baseline_tok_s - deterministic_tok_s) / baseline_tok_s
"""
import argparse
import json
import os
import time

BATCH_INVARIANT = os.environ.get("VLLM_BATCH_INVARIANT", "0")

from vllm import LLM, SamplingParams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--num-prompts", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default=None, help="optional path to write JSON result")
    args = ap.parse_args()

    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    prompt = "Write a detailed, multi-paragraph essay about the history of computing."
    prompts = [prompt] * args.num_prompts

    llm = LLM(model=args.model, enforce_eager=True, enable_prefix_caching=False)

    # Warmup (kernel autotune / allocation) so we time steady state.
    _ = llm.generate(prompts[:4], sampling)

    t0 = time.perf_counter()
    outs = llm.generate(prompts, sampling)
    dt = time.perf_counter() - t0

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    tok_s = total_tokens / dt if dt > 0 else float("nan")

    print("\n========== BENCH RESULT ==========")
    print(f"VLLM_BATCH_INVARIANT = {BATCH_INVARIANT}")
    print(f"model                = {args.model}")
    print(f"prompts              = {args.num_prompts}")
    print(f"wall_time_s          = {dt:.2f}")
    print(f"total_output_tokens  = {total_tokens}")
    print(f"throughput_tok_s     = {tok_s:.1f}")
    print("==================================\n")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(
                {
                    "batch_invariant": BATCH_INVARIANT,
                    "model": args.model,
                    "num_prompts": args.num_prompts,
                    "wall_time_s": dt,
                    "total_output_tokens": total_tokens,
                    "throughput_tok_s": tok_s,
                },
                f,
                indent=2,
            )
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
