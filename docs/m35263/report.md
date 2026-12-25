# Benchmark R1 Independent Review: Hall-Petch Ice Strengthening (TP-HALL-PETCH-ICE)

## 1. Case Introduction
**Physics Background**: Polycrystalline ice yield strength follows the Hall-Petch grain-size strengthening law:
$$ \sigma_y(d) = \sigma_0 + k d^{-1/2} $$
where $\sigma_0$ is the intrinsic lattice resistance, $k$ is the Hall-Petch slope, and $d$ is the grain size.
**Literature Anchor**: Schulson (1999) "Brittle failure of ice", *Eng. Fract. Mech.* cites $k \sim 0.05-0.15$ MPa m$^{1/2}$ (mid 0.10).
**Parameters**:
- $\sigma_0 = 1.0$ MPa
- $k = 0.10$ MPa m$^{1/2}$
- $d = 1.0$ mm ($10^{-3}$ m)
**Target**: Verify the TensorPhysics implementation `hall_petch_yield` against the closed-form reference.

## 2. Methodology
**Implementation**: `src/tensorphysics/ice_crystal_plasticity/hall_petch.py` implements the analytic formula directly using `numpy`.
**Benchmark Script**: `benchmarks/TP-HALL-PETCH-ICE/run.py` performs:
1.  **Primary Benchmark**: Evaluates `hall_petch_yield` at $d=1$ mm and compares with the reference value.
2.  **Independent Re-verification**: Recomputes the closed form from scratch to validate the reference value in `case.json`.
3.  **Least-Squares Fit Recovery**: Generates synthetic data from the closed form and fits $(\sigma_0, k)$ to verify algorithmic consistency.
4.  **Sensitivity Analysis**: Sweeps $d$, $\sigma_0$, and $k$ to verify monotonicity and scaling.
**Toolchain**: Python 3, NumPy, Matplotlib.
**Reproduction Command**:
```bash
python benchmarks/TP-HALL-PETCH-ICE/run.py --sigma0 1e6 --k 0.1e6 --d 1e-3
```

## 3. Calculation Results
| Quantity | Reference (Pa) | Got (Pa) | Rel. Error | Tolerance | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $\sigma_y$ (d=1mm) | 4,162,300.0 | 4,162,277.66 | $5.37 \times 10^{-6}$ | 2% | **PASS** |

**Fit Recovery**:
- Input: $\sigma_0=1.0$ MPa, $k=0.10$ MPa m$^{1/2}$
- Recovered: $\sigma_0=1.000000$ MPa, $k=0.100000$ MPa m$^{1/2}$
- Fit Errors: $< 10^{-15}$ (machine precision)

## 4. Result Figures
![Hall-Petch Curve](artifacts/TP-HALL-PETCH-ICE/hall_petch_curve.png)
*Figure 1: Left - Linear Hall-Petch plot ($\sigma_y$ vs $d^{-1/2}$). Right - Log-log plot ($\sigma_y$ vs $d$). The benchmark point (black square) lies exactly on the theoretical curve.*

## 5. Notes & Limitations
- **Reference Value Rounding**: The `case.json` reference value (4,162,300 Pa) is a rounded representation of the exact closed form (4,162,277.66 Pa). The relative difference is negligible ($< 0.001\%$).
- **Scope**: This benchmark verifies the *analytic implementation* of the Hall-Petch law. It does not validate the physical accuracy of the parameters ($\sigma_0, k$) against experimental data, which is a separate calibration task.
- **Code Integrity**: Independent review confirms no tampering with reference values or tolerances. The implementation is a direct, correct translation of the formula.

## 6. Error Judgment
- **Yield Strength Error**: $5.37 \times 10^{-6}$ (0.0005%).
- **Is it < 3%?**: **YES**. The error is orders of magnitude below the 3% threshold (and even below the 2% benchmark tolerance).
- **Conclusion**: The implementation is numerically exact within floating-point precision. The benchmark **PASS** is justified.
