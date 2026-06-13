#!/usr/bin/env python3
"""
Realistic demonstration: the SAME prompt fired under varying CONCURRENT load.

Unlike repro_offline.py (which forces batch size by replicating prompts), here the
server's dynamic batching decides the batch size based on how many requests are
in flight -- exactly the real-world mechanism. We fire the target prompt alongside
(concurrency - 1) filler requests, all at once, and record the target's completion.
If the target output changes with concurrency, batch size is leaking into the result.

Usage:
    # Terminal 1 (baseline):
    #   vllm serve Qwen/Qwen3-8B --port 8000 --enforce-eager --no-enable-prefix-caching
    # Terminal 1 (deterministic):
    #   VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-8B --port 8000 --enforce-eager --no-enable-prefix-caching
    #
    # Terminal 2:
    python online_concurrency.py --model Qwen/Qwen3-8B --concurrencies 1,4,16,64 --trials 5

Requires: pip install openai
"""
import argparse
import concurrent.futures
import hashlib
import json
import os

from openai import OpenAI

TARGET_PROMPT = "Tell me about Richard Feynman."
FILLER_PROMPT = "Write a short poem about the number {}."


def short_hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def one_request(client, model, prompt, max_tokens, temperature, seed):
    r = client.completions.create(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )
    return r.choices[0].text


def run_trial(client, model, concurrency, max_tokens, temperature, seed):
    """Fire `concurrency` requests simultaneously; index 0 is the target."""
    prompts = [TARGET_PROMPT] + [FILLER_PROMPT.format(i) for i in range(concurrency - 1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(one_request, client, model, p, max_tokens, temperature, seed)
            for p in prompts
        ]
        results = [f.result() for f in futs]
    return results[0]  # the target completion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--concurrencies", default="1,4,16,64")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/online_results.json")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    concurrencies = [int(x) for x in args.concurrencies.split(",")]

    seen = {}   # hash -> list of (concurrency, trial)
    rows = []
    for c in concurrencies:
        for t in range(args.trials):
            txt = run_trial(client, args.model, c, args.max_tokens,
                            args.temperature, args.seed)
            h = short_hash(txt)
            seen.setdefault(h, []).append((c, t))
            rows.append({"concurrency": c, "trial": t, "hash": h})
            print(f"concurrency={c:>4}  trial={t}  hash={h}")

    distinct = len(seen)
    verdict = ("deterministic  ✅" if distinct == 1
               else "output depends on concurrent load  ❌")
    print(f"\nDistinct target completions across all trials: {distinct}  ->  {verdict}\n")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"distinct_target_completions": distinct, "rows": rows}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
