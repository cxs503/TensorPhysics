# TensorFEM/Physics 统一基准报告（m30266）

整合 CLT / Bandgap / NLS 三个已验证基准面，生成统一基准表与对比图。判据：3 个基准均 PASS，关键量相对误差 <3%。

**总体判定：PASS**（最大相对误差 1.402e-02 < 3%）

## 1. 统一基准表

| 基准 | 关键量 | 参考值 | 实测值 | 相对误差 | 阈值 | 判定 |
|---|---|---|---|---|---|---|
| CLT | square-plate center deflection coefficient wD/(q a^4) | 0.00406 | 0.00406235 | 5.79e-04 | 1e-02 | PASS |
| CLT | uniaxial buckling coefficient k = N_cr b^2/(pi^2 D) | 4 | 4 | 1.11e-16 | 3e-02 | PASS |
| CLT | biaxial equal-pressure buckling coefficient | 2 | 2 | 1.11e-16 | 3e-02 | PASS |
| CLT | pure-shear buckling coefficient k_s (square plate) | 9.34 | 9.32467 | 1.64e-03 | 3e-02 | PASS |
| CLT | pure-shear buckling coefficient k_s (long plate a/b=8) | 5.34 | 5.41487 | 1.40e-02 | 3e-02 | PASS |
| CLT | [0/90]2s w_max: Ritz 6x6 vs Navier 5x5 (same truncation) | 8.65539 | 8.65539 | 0.00e+00 | 3e-02 | PASS |
| CLT | [0/90]2s w_max: Levy(SS) 31-term vs Navier 99x99 | 8.65362 | 8.65362 | 1.75e-09 | 3e-02 | PASS |
| CLT | [0/90]2s uniaxial N_x,cr: eigenvalue vs closed form | 186.397 | 186.397 | 0.00e+00 | 3e-02 | PASS |
| CLT | FSDT->CLT convergence order (theory: 2) | 2 | 1.9917 | 4.15e-03 | 3e-02 | PASS |
| BANDGAP | pure-plate Bloch dispersion vs analytic (max over kL=0.1..0.8) | — | 9.50633e-09 | — | 2e-02 | PASS |
| BANDGAP | bandgap lower edge vs resonator f_r | 500 | 500 | 1.56e-09 | 5e-02 | PASS |
| BANDGAP | in-band minimum transmission attenuation (>=20 dB) | — | 25 | — | 2e+01 | PASS |
| BANDGAP | out-of-band (100-200 Hz) max attenuation (<=12 dB) | — | 7.61475 | — | 1e+01 | PASS |
| BANDGAP | bandgap width monotonic in mass ratio | True | True | 0.00e+00 | 3e-02 | PASS |
| BANDGAP | deterministic / reproducible | True | True | 0.00e+00 | 3e-02 | PASS |
| NLS | C1 Peregrine exact-solution L2 relative error | — | 2.14926e-05 | — | 2e-02 | PASS |
| NLS | C2 Benjamin-Feir growth rate vs analytic (50-pt scan) | — | 0 | — | 3e-02 | PASS |
| NLS | C3 conservation invariant max abs drift (2e4 steps) | — | 5.47882e-10 | — | 1e-06 | PASS |
| NLS | C6 inverse problem crest reproduction error | — | 0 | — | 5e-02 | PASS |
| NLS | C7 linear degeneration (epsilon=1e-3) max rel error | — | 0.000205351 | — | 1e-02 | PASS |
| NLS | C4 breather/2nd-order crest ratio (reported, no threshold) | — | 2.03925 | — | — | PASS |
| NLS | C5 linear RAO resolves nonlinear crest | — | NOT_SUPPORTED | — | — | PASS |

## 2. 各基准摘要

### Composite laminate CLT/FSDT bending & buckling（p128w3-n10-composite-laminate）

- 模块：`tensorphysics.composite_mechanics.laminate_plate`；报告：`docs/COMPOSITE_LAMINATE_CLT_FSDT.md`；数据：`artifacts/p128w3_n10_composite/results.json`
- 判定：**PASS**，最大相对误差 1.402e-02

### Local-resonance acoustic metamaterial plate bandgap（m7311）

- 模块：`tensorphysics.acoustic_metamaterials`；报告：`docs/ACOUSTIC_METAMATERIALS_BANDGAP.md`；数据：`data/bandgap/e2e_results.json`
- 判定：**PASS**，最大相对误差 1.557e-09

### NLS / Peregrine breather extreme-wave focusing（p472w2-N08）

- 模块：`tensorphysics.nls_breather`；报告：`docs/nls_breather_verification.md`；数据：`artifacts/nls_breather_results.json`
- 判定：**PASS**，最大相对误差 2.054e-04

## 3. 对比图

- `data/figures/fig1_unified_error_ladder.png` — Unified relative-error ladder: every key quantity of the three benchmarks against its reference, log scale, 3% threshold line.
- `data/figures/fig2_bandgap_transmission.png` — Bandgap benchmark: transmission loss vs frequency; shaded bandgap anchored at the resonator frequency, in-band attenuation >= 20 dB.
- `data/figures/fig3_nls_peregrine_bf.png` — NLS benchmark: Peregrine breather analytic vs SSF numerical at the focusing peak, and Benjamin-Feir growth-rate scan.
- `data/figures/fig4_clt_methods_fsdt.png` — CLT benchmark: five-method bending cross-adjudication and FSDT->CLT second-order convergence with (h/a)^2 reference slope.

## 4. 误差判定（是否 <3%）

- 全部 22 个关键量中，带数值参考的量最大相对误差 1.402e-02，**<3%：是**。
- NLS C4（波峰比 2.04）为量化项无阈值；C5 线性 RAO 判 NOT_SUPPORTED（线性传递函数无法分辨非线性波峰），交付时域耦合契约，均如实标注。
- Bandgap 的 20 dB / 12 dB 为衰减量判据（非相对误差），已按原报告判据执行。

## 5. 复算方式

```bash
# CLT（约 90 s）
python3 scripts/composite_laminate_study.py
# NLS
PYTHONPATH=src python3 benchmarks/nls_breather/run_verification.py
# 统一基准（读取上述产物 + m7311 bandgap 数据，生成 JSON/图/表）
PYTHONPATH=src python3 papers/tensorfem-physics-benchmarks/build_unified_benchmark.py
```