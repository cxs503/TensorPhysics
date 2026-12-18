# TP-IFORM-CONTOUR Benchmark Audit Report (m33129)

## 1. Case Introduction
**Objective:** Independent verification of the TensorPhysics IFORM (Inverse First-Order Reliability Method) environmental contour implementation.
**Physics:** The IFORM maps a beta-radius circle in standard-normal space back to a metocean ($H_s$, $T_z$) contour. By construction:
1.  The largest significant wave height ($H_s$) on the contour equals the marginal return value $F_H^{-1}(\Phi(\beta))$ exactly.
2.  The outside-contour probability is $P(u_1^2 + u_2^2 > \beta^2) = \exp(-\beta^2/2)$ for the 2-D standard normal.

**Reference Values (Winterstein et al. 1993; DNV-RP-C205 App. 3):**
*   `max_hs_on_contour`: 7.3530800949 m
*   `outside_contour_probability`: 0.06680701

**Tolerance:** 1% relative error.

## 2. Method & Implementation
**Source Code:** `src/tensorphysics/design_sea_state/`
*   `iform.py`: Contour generation (`iform_contour`, `contour_max_hs`).
*   `reliability_index.py`: Probability content calculation (`pout_from_beta_contour`).
*   `api.py`: Model building (`build_model`).

**Verification Flow:**
1.  **Reference Audit:** Recomputed reference values using `scipy.stats.weibull_min.ppf` and `math.exp` to confirm the design values.
2.  **Model Construction:** Built the sea-state model with 3-param Weibull $H_s$ marginal ($k=1.6, \alpha=2.6, \gamma=0.6$) and Haver-Nyhus log-normal $T_z|H_s$ conditional.
3.  **Contour Generation:** Generated the IFORM contour at $\beta \approx 2.326$ (1% annual exceedance) with 72 angles.
4.  **Comparison:** Compared `got` values (from TensorPhysics) against audited references.
5.  **Convergence:** Performed angle refinement (36/72/144/288), Monte Carlo probability content (100k samples), and beta sweep (10%/1%/0.1%).

## 3. Parameters
| Parameter | Value | Unit |
|-----------|-------|------|
| $\beta$ | 2.3263478740408408 | - |
| $n_{\theta}$ | 72 | - |
| $k$ (Weibull shape) | 1.6 | - |
| $\alpha$ (Weibull scale) | 2.6 | m |
| $\gamma$ (Weibull loc) | 0.6 | m |
| Annual Exceedance | 0.01 | - |

## 4. Results: Ref vs Got
| Quantity | Reference | Got (TensorPhysics) | Rel Error | Pass? |
|----------|-----------|---------------------|-----------|-------|
| `max_hs_on_contour` | 7.3530800949 | 7.353080094868197 | 4.33e-12 | ✅ |
| `outside_contour_probability` | 0.06680701 | 0.06680701322667419 | 4.83e-08 | ✅ |

**Verdict:** PASS (both within 1% tolerance).

## 5. Convergence & Sensitivity
1.  **Angle Refinement:** `max_hs` is stable at 7.353080094868197 for $n_{\theta} \ge 36$. Response peak ($H_s^2 T_z$) converges to ~415.7 as $n_{\theta}$ increases.
2.  **Monte Carlo Probability Content:** Measured $0.06745$ vs target $0.06681$ (rel error 0.96%, within binomial SE).
3.  **Beta Sweep:** Anchor identity holds at 10%, 1%, and 0.1% annual exceedance levels (rel error 0.0).

## 6. Failure Modes & Artifacts
*   **Tamper Check:** No tampering detected. `run.py` computes values dynamically. Tolerance matches spec.
*   **Independence:** Reference values independently verified with scipy.
*   **Artifacts:**
    *   `benchmarks/TP-IFORM-CONTOUR/results.json`
    *   `benchmarks/TP-IFORM-CONTOUR/verdict.json`
    *   `benchmarks/TP-IFORM-CONTOUR/audit.json`
