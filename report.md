# TP-SHAFT-TORSION-NEWMARK: Independent Verification Report (m35196 R3)

## 1. Case Introduction
**Physics**: Transient torsional response of a uniform fixed-free shaft to a harmonic tip torque $T(t) = T_0 \sin(\omega t)$.
**Geometry**: Uniform shaft, $L=5.0$ m, $J=0.006136$ m$^4$.
**Material**: $G=80$ GPa, $\rho=7850$ kg/m$^3$.
**Loading**: $T_0=1000$ N·m, $\omega=62.83$ rad/s (10 Hz).
**Key Parameter**: $\omega \ll \omega_1$ (10 Hz vs 1003 Hz), quasi-static regime.
**Target Quantity**: Max twist angle at free end, $\theta_{\text{max}}$.

## 2. Method & Implementation
- **Reference**: Exact modal superposition solution (closed-form) implemented in `run_fast.py::modal_superposition_exact`. Converged with $n_{\text{modes}}=2000$.
- **Solver**: Newmark-$\beta$ (average acceleration, $\gamma=1/2, \beta=1/4$) with diagonal mass matrix and sparse stiffness matrix. $N=2000$ elements, $dt=10^{-5}$ s.
- **Verification**: Independent re-run of `run_fast.py` (skipping $O(N^2)$ energy diagnostic) to isolate the $\theta_{\text{max}}$ calculation.

## 3. Results
| Quantity | Reference (Exact) | Got (Newmark) | Rel. Error | Tolerance | Verdict |
|---|---|---|---|---|---|
| $\theta_{\text{max}}$ [rad] | $1.07209 \times 10^{-5}$ | $1.07228 \times 10^{-5}$ | $1.74 \times 10^{-4}$ (0.017%) | $1.0 \times 10^{-3}$ (0.1%) | **PASS** |
| $t_{\text{at\_max}}$ [s] | 0.62494 | 0.72514 | - | - | - |

## 4. Plots
![Transient Response](benchmarks/TP-SHAFT-TORSION-NEWMARK/plot_fast.png)
*Figure 1: Newmark-beta vs Exact modal superposition. Zoomed view shows phase alignment.*

## 5. Notes & Limitations
- **Phase Sensitivity**: $\theta_{\text{max}}$ is phase-sensitive. Without damping, the free-vibration tail never decays. The global max depends on the exact phase at $t_{\text{end}}$. $dt=10^{-5}$ is required to control phase drift; $dt=10^{-4}$ yields rel\_err $3.0 \times 10^{-3}$ (FAIL).
- **Energy Diagnostic**: The full solver's energy computation is $O(n_{\text{steps}} \cdot n_{\text{dof}}^2)$ and dominates runtime (~15 min). It is skipped in `run_fast.py` as it does not affect $\theta_{\text{max}}$.
- **Reference Correction**: The original design-sheet value $1.0 \times 10^{-3}$ rad was 98x the static tip angle ($T_0 L / GJ \approx 1.02 \times 10^{-5}$ rad) and was correctly corrected to the converged modal value.

## 6. Error Judgment
- $\theta_{\text{max}}$ rel. error = $1.74 \times 10^{-4} < 3\%$ (and $< 0.1\%$ tolerance). **PASS**.
- No tampering detected. Independent reproduction matches m35179 results to machine precision.
