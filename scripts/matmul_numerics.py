#!/usr/bin/env python3
"""
Matmul numerics lab (CPU-only, numpy). No GPU, no LLM required.

Demonstrates the *root causes* of the nondeterminism/accuracy story:
  1. summation_order   - FP addition is non-associative; order changes the result
  2. reduction_split   - the split-K effect on a real matmul, controllable on CPU
  3. precision_sweep   - fp16 vs fp32 vs fp64 error
  4. strassen          - asymptotically-faster algo has WORSE error and loses to BLAS
  5. approx_matmul     - random-projection sketch: accuracy-for-speed tradeoff

Run all:        python matmul_numerics.py
Run one:        python matmul_numerics.py --only strassen
"""
import argparse
import time

import numpy as np


def banner(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# 1. Summation order: FP addition is non-associative
# ---------------------------------------------------------------------------
def exp_summation_order(seed=0):
    banner("1. SUMMATION ORDER  (FP addition is non-associative)")
    rng = np.random.default_rng(seed)
    n = 1_000_00
    # Mix of large and tiny magnitudes so rounding actually bites.
    x = (rng.standard_normal(n) * 1e6).astype(np.float32)
    x[::100] = (rng.standard_normal(len(x[::100])) * 1e-3).astype(np.float32)

    ref = np.float64(x.astype(np.float64).sum())  # high-precision reference

    def seq(a):            # left-to-right
        acc = np.float32(0.0)
        for v in a:
            acc = np.float32(acc + v)
        return acc

    orders = {
        "sequential       ": seq(x),
        "reversed         ": seq(x[::-1]),
        "ascending |x|    ": seq(x[np.argsort(np.abs(x))]),
        "descending |x|   ": seq(x[np.argsort(np.abs(x))[::-1]]),
        "numpy .sum()     ": np.float32(x.sum()),          # pairwise under the hood
        "math.fsum (exact)": np.float32(__import__("math").fsum(x.tolist())),
    }
    # a few random shuffles
    for i in range(3):
        p = rng.permutation(n)
        orders[f"shuffle #{i}       "] = seq(x[p])

    print(f"{'order':<20}{'fp32 result':>22}{'abs err vs fp64':>20}")
    vals = []
    for name, val in orders.items():
        err = abs(np.float64(val) - ref)
        vals.append(np.float64(val))
        print(f"{name:<20}{float(val):>22.6f}{err:>20.6f}")
    spread = max(vals) - min(vals)
    print(f"\nspread (max-min across orders): {spread:.6f}")
    print("takeaway: same numbers, different order -> different bits. "
          "ascending |x| is the most accurate naive order.")


# ---------------------------------------------------------------------------
# 2. Reduction split: the split-K effect on a matmul
# ---------------------------------------------------------------------------
def exp_reduction_split(seed=1):
    banner("2. REDUCTION SPLIT  (split-K changes matmul bits)")
    rng = np.random.default_rng(seed)
    m, k, n = 64, 4096, 64
    A = rng.standard_normal((m, k)).astype(np.float32)
    B = rng.standard_normal((k, n)).astype(np.float32)

    def matmul_seq(A, B):
        # single accumulator over the whole K dimension (one reduction order)
        out = np.zeros((A.shape[0], B.shape[1]), dtype=np.float32)
        for kk in range(A.shape[1]):
            out = (out + np.outer(A[:, kk], B[kk, :])).astype(np.float32)
        return out

    def matmul_splitk(A, B, splits=8):
        # split K into chunks, sum each chunk, then combine the partials
        kdim = A.shape[1]
        chunk = kdim // splits
        partials = []
        for s in range(splits):
            lo, hi = s * chunk, (s + 1) * chunk if s < splits - 1 else kdim
            partials.append((A[:, lo:hi] @ B[lo:hi, :]).astype(np.float32))
        out = np.zeros_like(partials[0])
        for p in partials:
            out = (out + p).astype(np.float32)
        return out

    c_seq = matmul_seq(A, B)
    c_spl = matmul_splitk(A, B, splits=8)
    c_ref = (A.astype(np.float64) @ B.astype(np.float64))

    identical = np.array_equal(c_seq, c_spl)
    max_diff = np.max(np.abs(c_seq.astype(np.float64) - c_spl.astype(np.float64)))
    err_seq = np.max(np.abs(c_seq.astype(np.float64) - c_ref))
    err_spl = np.max(np.abs(c_spl.astype(np.float64) - c_ref))
    print(f"sequential vs split-K bitwise identical? {identical}")
    print(f"max |difference| between the two strategies : {max_diff:.3e}")
    print(f"max error vs fp64 reference  sequential={err_seq:.3e}  split-K={err_spl:.3e}")
    print("takeaway: same matmul, two reduction schedules, different bits -- "
          "exactly the GPU split-K effect.")


# ---------------------------------------------------------------------------
# 3. Precision sweep
# ---------------------------------------------------------------------------
def exp_precision_sweep(seed=2):
    banner("3. PRECISION SWEEP  (fp16 vs fp32 vs fp64)")
    rng = np.random.default_rng(seed)
    m = k = n = 512
    A64 = rng.standard_normal((m, k))
    B64 = rng.standard_normal((k, n))
    ref = A64 @ B64  # fp64 reference

    print(f"{'dtype':<10}{'max abs err':>16}{'rel frobenius err':>22}")
    for dt in (np.float16, np.float32, np.float64):
        C = (A64.astype(dt) @ B64.astype(dt)).astype(np.float64)
        abs_err = np.max(np.abs(C - ref))
        rel = np.linalg.norm(C - ref) / np.linalg.norm(ref)
        print(f"{np.dtype(dt).name:<10}{abs_err:>16.3e}{rel:>22.3e}")
    print("note: bf16 isn't native in numpy; its error sits near fp16's "
          "(fewer mantissa bits than fp32). takeaway: fewer bits -> more error.")


# ---------------------------------------------------------------------------
# 4. Strassen vs classical: worse error, and BLAS still wins
# ---------------------------------------------------------------------------
def _strassen(A, B, cutoff=128):
    n = A.shape[0]
    if n <= cutoff:
        return A @ B  # bottom out into optimized BLAS
    h = n // 2
    A11, A12, A21, A22 = A[:h, :h], A[:h, h:], A[h:, :h], A[h:, h:]
    B11, B12, B21, B22 = B[:h, :h], B[:h, h:], B[h:, :h], B[h:, h:]
    M1 = _strassen(A11 + A22, B11 + B22, cutoff)
    M2 = _strassen(A21 + A22, B11, cutoff)
    M3 = _strassen(A11, B12 - B22, cutoff)
    M4 = _strassen(A22, B21 - B11, cutoff)
    M5 = _strassen(A11 + A12, B22, cutoff)
    M6 = _strassen(A21 - A11, B11 + B12, cutoff)
    M7 = _strassen(A12 - A22, B21 + B22, cutoff)
    C = np.empty_like(A)
    C[:h, :h] = M1 + M4 - M5 + M7
    C[:h, h:] = M3 + M5
    C[h:, :h] = M2 + M4
    C[h:, h:] = M1 - M2 + M3 + M6
    return C


def exp_strassen(seed=3):
    banner("4. STRASSEN vs CLASSICAL  (worse error; BLAS still wins on time)")
    rng = np.random.default_rng(seed)
    n = 1024  # power of two
    A = rng.standard_normal((n, n)).astype(np.float32)
    B = rng.standard_normal((n, n)).astype(np.float32)
    ref = A.astype(np.float64) @ B.astype(np.float64)

    t0 = time.perf_counter()
    c_blas = A @ B
    t_blas = time.perf_counter() - t0

    t0 = time.perf_counter()
    c_stra = _strassen(A, B, cutoff=128)
    t_stra = time.perf_counter() - t0

    err_blas = np.max(np.abs(c_blas.astype(np.float64) - ref))
    err_stra = np.max(np.abs(c_stra.astype(np.float64) - ref))
    print(f"matrix size: {n}x{n}  (fp32)")
    print(f"numpy @ (BLAS)   time={t_blas*1e3:7.1f} ms   max err vs fp64={err_blas:.3e}")
    print(f"Strassen (cut128) time={t_stra*1e3:7.1f} ms   max err vs fp64={err_stra:.3e}")
    print(f"\nStrassen is {t_stra/t_blas:.1f}x the time of BLAS, "
          f"and {err_stra/err_blas:.1f}x the error.")
    print("takeaway: fewer multiplies on paper, but recursion + extra adds lose to "
          "optimized classical GEMM, and rounding is worse.")


# ---------------------------------------------------------------------------
# 5. Approximate matmul via random projection (sketching)
# ---------------------------------------------------------------------------
def exp_approx_matmul(seed=4):
    banner("5. APPROXIMATE MATMUL via LOW-RANK  (structure enables the speed/accuracy trade)")
    rng = np.random.default_rng(seed)
    m = k = n = 512
    B = rng.standard_normal((k, n))

    def make_A(decay):
        # A with a controlled singular-value spectrum: sigma_i ~ decay**i
        U, _ = np.linalg.qr(rng.standard_normal((m, k)))
        Vt, _ = np.linalg.qr(rng.standard_normal((k, k)))
        sig = decay ** np.arange(k)
        return (U * sig) @ Vt, sig

    for label, decay in [("fast-decaying spectrum (structured)", 0.90),
                         ("nearly-flat spectrum (unstructured)", 0.999)]:
        A, sig = make_A(decay)
        exact = A @ B
        fro = np.linalg.norm(exact)
        # one-time offline factorization, then a CHEAP apply per B
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        print(f"\n[{label}]   (sigma_1 / sigma_{k} = {sig[0] / sig[-1]:.1e})")
        print(f"{'rank r':>8}{'rel froben err':>18}{'apply FLOP saving':>20}")
        for r in (16, 32, 64, 128, 256):
            # A_r @ B computed via the rank-r factors: U_r (S_r (Vt_r B))
            approx = (U[:, :r] * S[:r]) @ (Vt[:r] @ B)
            rel = np.linalg.norm(approx - exact) / fro
            saving = (m * k * n) / (r * n * (k + m))   # full apply vs factored apply
            flag = "  <- tiny error, big saving" if rel < 1e-2 else ""
            print(f"{r:>8}{rel:>18.3e}{saving:>18.1f}x{flag}")

    print("\ntakeaway: when the spectrum decays (real weights/activations often do), a "
          "rank-r factor reproduces the product to tiny error at a large FLOP saving. "
          "A flat (random) spectrum has no such structure, so error stays high. This is "
          "the principle behind low-rank adapters, and the cousin of quantization.")


EXPERIMENTS = {
    "summation_order": exp_summation_order,
    "reduction_split": exp_reduction_split,
    "precision_sweep": exp_precision_sweep,
    "strassen": exp_strassen,
    "approx_matmul": exp_approx_matmul,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(EXPERIMENTS), default=None,
                    help="run a single experiment (default: run all)")
    args = ap.parse_args()
    print(f"numpy {np.__version__}")
    to_run = [args.only] if args.only else list(EXPERIMENTS)
    for name in to_run:
        EXPERIMENTS[name]()
    print()


if __name__ == "__main__":
    main()
