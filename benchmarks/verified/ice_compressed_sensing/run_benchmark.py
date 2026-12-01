#!/usr/bin/env python3
"""Ice-load compressed-sensing reconstruction benchmark (R73 / TensorPhysics).

Reconstructs a full-ship ice-load distribution (N=64 hull stations, K=10-sparse
in the DCT basis) from M sparse strain measurements (sigma=1% Gaussian noise),
quantifies the reconstruction-error vs sensor-count tradeoff, and compares
against the full-measurement (M=N) baseline.

Synthetic reference (absorbed):  M=20, K=10, sigma=1%.

Criteria (machine-checkable):
  (a) L2 relative reconstruction error < 10% at M=20, K=10, sigma=1%
  (b) sparsity: top-K DCT coefficient energy >= 90%
  (c) sensor sweep M in {5,10,20,40}: error monotonically decreases
  (d) full-measurement baseline: compression ratio vs error tradeoff
  (e) every criterion number is read from comparison.json (no hand-copy)

Physical model
--------------
The hull is discretised into N load stations (bow -> stern).  During an ice
impact event the distributed load q(x,t) is a smooth, approximately K-sparse
field in the DCT basis (a few dominant low-frequency spatial modes carry
>= 90% of the energy).  M strain gauges each record a weighted combination of
the distributed load (random-Gaussian influence matrix Phi), so
    y = Phi @ q + n ,   n ~ N(0, sigma^2),  sigma = 1% of measurement RMS.
The full N-station load is recovered from the M < N measurements.

Reconstruction methods
----------------------
* bandlimited L1 + debias  (primary, model-based CS): L1 basis pursuit on the
  low-frequency subspace (B=20 modes) followed by least-squares debiasing on
  the recovered K=10 support.  Exploits the physical smoothness of ice loads.
* bandlimited least-squares (B=20): plain LS on the low-frequency subspace.
* generic L1 (FISTA, full basis): textbook CS, no bandlimited prior.
* OMP (full basis): greedy CS.

Outputs
-------
comparison.json                 -- all criterion numbers + per-M statistics
reconstruction_error_curve.png  -- error vs M curve (all methods + baseline)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.fft import dct, idct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N = 64            # hull load stations (bow -> stern)
K = 10            # sparsity level (dominant DCT modes)
B = 20            # bandlimited subspace width (low-frequency modes)
M_SWEEP = [5, 10, 20, 40]
SIGMA = 0.01      # measurement noise level (1% of measurement RMS)
T = 16            # time steps in the ice-impact event
N_TRIALS = 20     # independent trials (random signal / sensing / noise)
SEED = 20261201
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Basis / signal
# ---------------------------------------------------------------------------
def dct_matrix(n: int) -> np.ndarray:
    """DCT-II synthesis matrix D (orthonormal): x = D @ c, c = D.T @ x."""
    D = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        D[:, j] = idct(e, norm="ortho")
    return D


def dct_coefficients(x: np.ndarray) -> np.ndarray:
    """DCT-II coefficients of a signal (orthonormal)."""
    return dct(x, norm="ortho")


def top_k_energy_fraction(c: np.ndarray, k: int) -> float:
    """Energy fraction carried by the top-K |coefficients|."""
    c = np.asarray(c, dtype=float)
    order = np.argsort(np.abs(c))[::-1][:k]
    return float(np.sum(c[order] ** 2) / np.sum(c ** 2))


def gauss_pulse(n: int, xc: float, w: float) -> np.ndarray:
    """Localised ice-load profile: Gaussian bump centred at ``xc``."""
    x = np.arange(n)
    q = np.exp(-(x - xc) ** 2 / (2.0 * w ** 2))
    return q / np.linalg.norm(q)


def traveling_pulse_series(n: int, t: int, rng: np.random.Generator):
    """Time-series of an ice impact: a Gaussian load pulse that travels from
    the bow (x~8) toward mid-hull (x~40) with a smooth amplitude envelope."""
    xc_t = np.linspace(8.0, 40.0, t)
    amp_t = 1.0 + 0.5 * np.sin(np.linspace(0.0, 2.0 * np.pi, t))
    w = 5.0
    series = []
    for tt in range(t):
        q = gauss_pulse(n, xc_t[tt], w) * amp_t[tt]
        series.append(q / np.linalg.norm(q))
    return np.array(series)


# ---------------------------------------------------------------------------
# Sensing
# ---------------------------------------------------------------------------
def gaussian_sensing(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random-Gaussian strain influence matrix (M x N), unit-variance rows."""
    return rng.standard_normal((m, n)) / np.sqrt(m)


def noise_std_from_snr(y: np.ndarray, sigma: float) -> float:
    """Noise std such that sigma = noise / measurement RMS."""
    return float(sigma * np.linalg.norm(y) / np.sqrt(y.size))


def add_measurement_noise(y: np.ndarray, sigma: float,
                          rng: np.random.Generator) -> np.ndarray:
    """y + Gaussian noise at the given relative level."""
    s = noise_std_from_snr(y, sigma)
    return y + rng.standard_normal(y.size) * s


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------
def fista_l1(y: np.ndarray, A: np.ndarray, lam: float,
             n_iter: int = 300, tol: float = 1e-9) -> np.ndarray:
    """L1 basis pursuit via FISTA:  min 0.5||y - A c||^2 + lam ||c||_1."""
    L = float(np.linalg.norm(A, 2) ** 2)
    c = np.zeros(A.shape[1])
    t = 1.0
    z = c.copy()
    for _ in range(n_iter):
        grad = A.T @ (A @ z - y)
        c_new = np.sign(z - grad / L) * np.maximum(np.abs(z - grad / L) - lam / L, 0.0)
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        z = c_new + (t - 1.0) / t_new * (c_new - c)
        if np.linalg.norm(c_new - c) < tol:
            c = c_new
            break
        c = c_new
        t = t_new
    return c


def omp(y: np.ndarray, A: np.ndarray, k: int) -> np.ndarray:
    """Orthogonal matching pursuit (greedy, k iterations)."""
    r = y.copy()
    supp = []
    for _ in range(k):
        corr = A.T @ r
        j = int(np.argmax(np.abs(corr)))
        supp.append(j)
        As = A[:, supp]
        cS, _, _, _ = np.linalg.lstsq(As, y, rcond=None)
        r = y - As @ cS
    c_hat = np.zeros(A.shape[1])
    c_hat[supp] = cS
    return c_hat


def bandlimited_l1_debias(y: np.ndarray, A: np.ndarray, b: int, k: int,
                          lam: float) -> np.ndarray:
    """Model-based CS: L1 on the low-frequency B-subspace, then LS debiasing
    on the recovered K-support.  Exploits the physical smoothness of ice loads
    (the K dominant modes live in the low-frequency band)."""
    Ab = A[:, :b]
    cB = fista_l1(y, Ab, lam)
    supp = np.argsort(np.abs(cB))[::-1][:k]
    As = Ab[:, supp]
    cS, _, _, _ = np.linalg.lstsq(As, y, rcond=None)
    c_hat = np.zeros(A.shape[1])
    c_hat[supp] = cS
    return c_hat


def bandlimited_ls(y: np.ndarray, A: np.ndarray, b: int) -> np.ndarray:
    """Least-squares on the low-frequency B-subspace (no sparsity prior)."""
    As = A[:, :b]
    cS, _, _, _ = np.linalg.lstsq(As, y, rcond=None)
    c_hat = np.zeros(A.shape[1])
    c_hat[:b] = cS
    return c_hat


def l2_rel_error(x_hat: np.ndarray, x: np.ndarray) -> float:
    """L2 relative reconstruction error ||x_hat - x|| / ||x||."""
    return float(np.linalg.norm(x_hat - x) / np.linalg.norm(x))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def run_benchmark() -> dict:
    rng = np.random.default_rng(SEED)
    D = dct_matrix(N)

    # --- synthetic reference: time-series of ice impact loads ---------------
    series = traveling_pulse_series(N, T, rng)
    # sparsity verification on the synthetic signal
    topk_energy = []
    for tt in range(T):
        c = dct_coefficients(series[tt])
        topk_energy.append(top_k_energy_fraction(c, K))
    sparsity_topk = float(np.mean(topk_energy))
    sparsity_min = float(np.min(topk_energy))

    # --- per-M statistics for each method -----------------------------------
    methods = {
        "bandlimited_l1_debias": lambda y, A, M: bandlimited_l1_debias(
            y, A, B, K, noise_std_from_snr(y, SIGMA) * np.sqrt(2 * np.log(B))),
        "bandlimited_ls": lambda y, A, M: bandlimited_ls(y, A, B),
        "generic_l1": lambda y, A, M: fista_l1(
            y, A, noise_std_from_snr(y, SIGMA) * np.sqrt(2 * np.log(N))),
        "omp": lambda y, A, M: omp(y, A, K),
    }

    stats = {name: {M: [] for M in M_SWEEP} for name in methods}
    for trial in range(N_TRIALS):
        for M in M_SWEEP:
            Phi = gaussian_sensing(M, N, rng)
            A = Phi @ D
            for tt in range(T):
                q = series[tt]
                y = Phi @ q
                y_n = add_measurement_noise(y, SIGMA, rng)
                for name, fn in methods.items():
                    c_hat = fn(y_n, A, M)
                    q_hat = idct(c_hat, norm="ortho")
                    stats[name][M].append(l2_rel_error(q_hat, q))

    # --- full-measurement baseline (M = N) ----------------------------------
    full_err = {name: [] for name in methods}
    for trial in range(N_TRIALS):
        M = N
        Phi = gaussian_sensing(M, N, rng)
        A = Phi @ D
        for tt in range(T):
            q = series[tt]
            y = Phi @ q
            y_n = add_measurement_noise(y, SIGMA, rng)
            for name, fn in methods.items():
                c_hat = fn(y_n, A, M)
                q_hat = idct(c_hat, norm="ortho")
                full_err[name].append(l2_rel_error(q_hat, q))

    # --- aggregate -----------------------------------------------------------
    def agg(errs):
        e = np.asarray(errs)
        return {
            "median": float(np.median(e)),
            "mean": float(np.mean(e)),
            "p90": float(np.percentile(e, 90)),
            "min": float(np.min(e)),
            "max": float(np.max(e)),
            "n_samples": int(e.size),
        }

    per_m = {name: {str(M): agg(stats[name][M]) for M in M_SWEEP}
             for name in methods}
    full = {name: agg(full_err[name]) for name in methods}

    # --- criterion evaluation -------------------------------------------------
    ref = per_m["bandlimited_l1_debias"]["20"]
    crit_a = ref["median"] < 0.10
    crit_b = sparsity_topk >= 0.90
    # monotonic decrease of the median error across M sweep
    med_seq = [per_m["bandlimited_l1_debias"][str(M)]["median"] for M in M_SWEEP]
    crit_c = all(med_seq[i] >= med_seq[i + 1] for i in range(len(med_seq) - 1))
    # compression ratio at M=20 vs full baseline
    comp_ratio = N / 20.0
    crit_d = full["bandlimited_l1_debias"]["median"] < ref["median"]

    result = {
        "meta": {
            "task": "R73 ice-load time-series compressed-sensing reconstruction",
            "repo": "TensorPhysics",
            "N_hull_stations": N,
            "K_sparsity": K,
            "B_bandlimited_subspace": B,
            "M_sweep": M_SWEEP,
            "sigma_noise": SIGMA,
            "T_time_steps": T,
            "n_trials": N_TRIALS,
            "seed": SEED,
            "synthetic_reference": {"M": 20, "K": 10, "sigma": 0.01},
        },
        "sparsity_verification": {
            "topK_energy_mean": sparsity_topk,
            "topK_energy_min": sparsity_min,
            "criterion_b_pass": crit_b,
        },
        "per_M_statistics": per_m,
        "full_measurement_baseline": full,
        "compression_ratio_at_M20": comp_ratio,
        "criteria": {
            "a_recon_error_lt_10pct_at_M20": {
                "pass": crit_a,
                "value_median": ref["median"],
                "value_mean": ref["mean"],
                "threshold": 0.10,
            },
            "b_sparsity_topK_energy_ge_90pct": {
                "pass": crit_b,
                "value": sparsity_topk,
                "threshold": 0.90,
            },
            "c_monotonic_decrease_M_sweep": {
                "pass": crit_c,
                "median_sequence": med_seq,
            },
            "d_full_baseline_compression_tradeoff": {
                "pass": crit_d,
                "compression_ratio": comp_ratio,
                "full_median_error": full["bandlimited_l1_debias"]["median"],
                "M20_median_error": ref["median"],
            },
        },
    }
    return result


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def make_figure(result: dict, path: str) -> None:
    M = [int(m) for m in result["per_M_statistics"]["bandlimited_l1_debias"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, style in [
        ("bandlimited_l1_debias", "o-"),
        ("bandlimited_ls", "s--"),
        ("generic_l1", "^-."),
        ("omp", "d:"),
    ]:
        med = [result["per_M_statistics"][name][str(m)]["median"] for m in M]
        ax.semilogy(M, med, style, label=name, lw=1.8)
    # full baseline
    ax.axhline(result["full_measurement_baseline"]["bandlimited_l1_debias"]["median"],
               color="k", ls="--", lw=1,
               label="full baseline (M=N=64)")
    ax.axhline(0.10, color="r", ls=":", lw=1.2, label="criterion (a): 10%")
    ax.set_xlabel("number of strain sensors M")
    ax.set_ylabel("L2 relative reconstruction error (median)")
    ax.set_title("Ice-load CS reconstruction: error vs sensor count\n"
                 "(N=64, K=10, sigma=1%, synthetic reference)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    result = run_benchmark()
    json_path = os.path.join(OUT_DIR, "comparison.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)
    make_figure(result, os.path.join(OUT_DIR, "reconstruction_error_curve.png"))
    print("Wrote", json_path)
    print("Wrote", os.path.join(OUT_DIR, "reconstruction_error_curve.png"))
    print("\n".join(
        f"  {k}: pass={v['pass']} value={v.get('value', v.get('value_median'))}"
        for k, v in result["criteria"].items()))
