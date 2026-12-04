"""
Reproducible runtime benchmark comparing pisakit's rank-2 BLAS contraction
against an explicit Python loop across M=10 plausible values and R=80 Fay BRR
replicate weights (810 weighted regressions per model).
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from pisakit.models import _solve_batched_wls


def _naive_python_loop_wls(
    x_mat: np.ndarray, y_mat: np.ndarray, w_all: np.ndarray
) -> np.ndarray:
    """Solve all (1+R) x M weighted least-squares problems with explicit Python loops."""
    n_w = w_all.shape[1]
    m_pvs = y_mat.shape[1]
    p_dim = x_mat.shape[1]
    out = np.empty((n_w, p_dim, m_pvs), dtype=np.float64)
    for r_i in range(n_w):
        w_r = w_all[:, r_i]
        xw = x_mat * w_r[:, None]
        xtx = xw.T @ x_mat
        xty = xw.T @ y_mat
        out[r_i] = np.linalg.solve(xtx, xty)
    return out


def run_runtime_benchmark(
    sample_sizes: tuple[int, ...] = (1000, 3000, 8000, 15000, 30000),
    p_dim: int = 8,
    m_pvs: int = 10,
    n_reps: int = 80,
    repeats: int = 5,
    seed: int = 2026,
) -> list[dict[str, float]]:
    """Measure median wall-clock runtime (ms) and speedup across sample sizes."""
    rng = np.random.default_rng(seed)
    n_weights = 1 + n_reps

    # Warm up BLAS kernels once before timing.
    x_w = np.column_stack([np.ones(200), rng.normal(size=(200, p_dim - 1))])
    y_w = rng.normal(size=(200, m_pvs))
    w_w = rng.uniform(0.5, 2.0, size=(200, n_weights))
    _ = _solve_batched_wls(x_w, y_w, w_w)
    _ = _naive_python_loop_wls(x_w, y_w, w_w)

    rows: list[dict[str, float]] = []
    for n_obs in sample_sizes:
        x_mat = np.column_stack([np.ones(n_obs), rng.normal(size=(n_obs, p_dim - 1))])
        y_mat = rng.normal(size=(n_obs, m_pvs))
        w_all = rng.uniform(0.5, 2.0, size=(n_obs, n_weights))

        blas_times: list[float] = []
        loop_times: list[float] = []
        max_err = 0.0
        for _ in range(repeats):
            t0 = time.perf_counter()
            b_blas = _solve_batched_wls(x_mat, y_mat, w_all)
            blas_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            b_loop = _naive_python_loop_wls(x_mat, y_mat, w_all)
            loop_times.append((time.perf_counter() - t1) * 1000.0)

            max_err = max(max_err, float(np.max(np.abs(b_blas - b_loop))))

        med_blas = statistics.median(blas_times)
        med_loop = statistics.median(loop_times)
        rows.append(
            {
                "n_obs": float(n_obs),
                "blas_ms": med_blas,
                "loop_ms": med_loop,
                "speedup": med_loop / max(med_blas, 1e-9),
                "max_abs_err": max_err,
            }
        )
    return rows


def main() -> None:
    """CLI entry point for reproducing the BLAS vs. loop runtime scaling table."""
    parser = argparse.ArgumentParser(description="Benchmark pisakit batched BLAS WLS vs. loop.")
    parser.add_argument("--repeats", type=int, default=5, help="Timing repeats per sample size.")
    args = parser.parse_args()

    results = run_runtime_benchmark(repeats=args.repeats)
    print(f"{'N':>8s} | {'BLAS (ms)':>10s} | {'Loop (ms)':>10s} | {'Speedup':>8s} | {'Max |err|':>10s}")
    print("-" * 58)
    for row in results:
        print(
            f"{int(row['n_obs']):8d} | {row['blas_ms']:10.2f} | "
            f"{row['loop_ms']:10.2f} | {row['speedup']:7.2f}x | {row['max_abs_err']:10.2e}"
        )


if __name__ == "__main__":
    main()
