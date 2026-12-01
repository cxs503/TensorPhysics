#!/usr/bin/env python3
"""Field-comparison figure for the R73 ice-load CS benchmark.

Shows, at a representative time step of the synthetic ice-impact event:
  * the true ice-load distribution q(x) along the N=64 hull stations,
  * the load reconstructed from M=20 strain measurements (bandlimited L1+debias),
  * the DCT coefficient spectra (true vs reconstructed, K=10 dominant modes).

Output: field_reconstruction.png
"""

import json
import os

import numpy as np
from scipy.fft import idct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys_path = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, sys_path)
from run_benchmark import (
    dct_matrix, dct_coefficients, gauss_pulse, gaussian_sensing,
    add_measurement_noise, bandlimited_l1_debias,
    N, K, B, SIGMA, SEED,
)

OUT = os.path.join(sys_path, "field_reconstruction.png")


def main():
    rng = np.random.default_rng(SEED)
    D = dct_matrix(N)
    M = 20
    # representative time step: pulse centred at x=24 (mid-travel)
    q_true = gauss_pulse(N, 24.0, 5.0)
    Phi = gaussian_sensing(M, N, rng)
    A = Phi @ D
    y = Phi @ q_true
    y_n = add_measurement_noise(y, SIGMA, rng)
    lam = np.sqrt(2 * np.log(B)) * SIGMA * np.linalg.norm(y) / np.sqrt(M)
    c_hat = bandlimited_l1_debias(y_n, A, B, K, lam)
    q_hat = idct(c_hat, norm="ortho")

    c_true = dct_coefficients(q_true)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(N)
    ax1.plot(x, q_true, "k-", lw=2, label="true load q(x)")
    ax1.plot(x, q_hat, "r--", lw=1.8, label="reconstructed (M=20)")
    ax1.fill_between(x, q_true, q_hat, alpha=0.15, color="r")
    ax1.set_xlabel("hull station (bow -> stern)")
    ax1.set_ylabel("normalised ice load")
    ax1.set_title("Full-ship ice-load distribution: true vs reconstructed\n"
                  "(N=64, M=20, K=10, sigma=1%)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.semilogy(np.abs(c_true), "k-", lw=1.5, label="true |DCT coeff|")
    ax2.semilogy(np.abs(c_hat), "r--", lw=1.5, label="reconstructed |DCT coeff|")
    ax2.axvspan(0, K, color="g", alpha=0.12, label=f"K={K} dominant modes")
    ax2.set_xlabel("DCT mode index")
    ax2.set_ylabel("|coefficient| (log)")
    ax2.set_title("DCT sparsity: top-K energy >= 90%")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
