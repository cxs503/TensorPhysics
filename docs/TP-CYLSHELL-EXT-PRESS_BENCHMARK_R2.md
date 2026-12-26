# TP-CYLSHELL-EXT-PRESS — Benchmark R2 verification report (mission m35420)

**Headline: PASS** — long-tube n=2 ovalization buckling pressure p_cr = 56598.53 Pa
(discrete ring eigenvalue, N = 192) vs Timoshenko & Gere reference 56593.406593 Pa,
relative error 0.0090 % ≤ tolerance 2 %, critical mode n = 2.

## 1. 案例介绍（物理背景 / 几何 / 参数）

A long thin isotropic cylindrical shell under uniform external pressure buckles in
the circumferential n = 2 ovalization mode (no axial variation). Classical long-tube
result (Timoshenko & Gere 1961, *Theory of Elastic Stability*, 2nd ed., Sec. 11.4;
von Mises 1914):

p_cr = E / (4 (1 - nu^2)) * (t / R)^3 = (n^2 - 1) * D_eff / R^3  at n = 2,
D_eff = E t^3 / (12 (1 - nu^2))  [Pa].

| parameter | value | unit |
|---|---|---|
| R (mid-surface radius) | 0.5 | m |
| t (wall thickness) | 0.005 | m |
| E (Young modulus) | 2.06e+11 | Pa |
| nu (Poisson ratio) | 0.3 | - |
| L/R | 20.0 | - |
| modes scanned | 2, 3, 4, 5, 6, 7, 8 | - |

Reference value re-verified four independent ways (all agree to
9.05e-05 relative; machine table value 56593.406593 Pa
matches the recomputed closed form to 0.0e+00):

| method | p_cr [Pa] |
|---|---|
| direct closed form E / (4 (1 - nu^2)) (t/R)^3 | 56593.4066 |
| n = 2 ring formula (n^2 - 1) D_eff / R^3 | 56593.4066 |
| minimum over n = 2..20 of the ring formula | 56593.4066 |
| discrete ring eigenvalue (N = 192) | 56598.5279 |

→ 设计参考值无误，未作修正。

## 2. 方法与实现

Two routes are evaluated; **the primary "got" of R2 is the independent numerical
eigenvalue route**, because the R1 route is tautological:

1. **R1 route (recorded for continuity)** — repository solver
   `CylindricalShellExternalPressure` (fem_classical 包中的 shell ring buckling 模块).
   That module *is* the closed-form expression p_n = (n^2 - 1) D_eff / R^3, so its
   agreement with the reference is exact by construction (rel_error = 0.00e+00)
   and carries no independent numerical evidence. Flagged as a benchmark-design
   weakness of round 1.
2. **R2 route (independent numerical eigenvalue, 新增验证仪器 ring_fem.py)** —
   discretised elastic ring: N straight corotational segments, stress-free segment
   length h0 = 2 pi R / N, stretching stiffness EA = E' t with plane-strain
   E' = E/(1 - nu^2), bending stiffness EI = D_eff = E' t^3 / 12, curvature taken as
   turning angle per segment, follower uniform external pressure with exact potential
   +p A (A = enclosed polygon area). Total potential Pi = U_el + p A. In the Fourier
   amplitude basis of mode n (radial/tangential, cos/sin, 4 dofs) the stability
   condition is the generalised eigenproblem K_n(p) phi = p (-G_n) phi, where K_n is
   the elastic Hessian at the uniformly pre-compressed equilibrium polygon
   (side length L(p) from d/dL [U_el + p A] = 0) and G_n the second derivative of the
   enclosed area. The pre-stress makes K_n weakly p-dependent, so the critical
   pressure is the fixed point p = p_crit(p), solved by bracketed bisection (48
   iterations). No closed-form buckling formula is used anywhere in this route.

Physics detail discovered while building the instrument: the classical
(n^2 - 1) D_eff / R^3 requires the O(a^2) mean radial contraction enforced by
inextensionality. Linear-only Hessian without pre-stress gives 226293.93 Pa
(4x too high at n = 2), and the pre-stress fixed point brings it to 56598.53 Pa —
i.e. the pre-compression softening carries exactly the missing factor n^2 = 4.

Toolchain: Python 3, numpy, scipy.linalg.eig (generalised eigenproblem), matplotlib.
Runtime: about 10 s on the local workstation (well below the 10 min cluster threshold).

## 3. 计算结果

| quantity | ref [Pa] | got [Pa] | rel_error | tol | verdict |
|---|---|---|---|---|---|
| p_cr (discrete ring, N = 192) | 56593.4066 | 56598.5279 | 9.049e-05 | 0.02 | PASS |
| p_cr (repo solver, closed-form route; reference only) | 56593.4066 | 56593.4066 | 0.000e+00 | 0.02 | PASS (tautological) |

Critical mode: n_crit = 2 (expected 2) — both routes give the minimum at n = 2.

Mode curve p_n for n = 2..8 (discrete ring N = 192 vs closed form):

| n | analytic [Pa] | discrete ring [Pa] | rel diff |
|---|---|---|---|
| 2 | 56593.41 | 56598.53 | +0.0090 % |
| 3 | 150915.75 | 150856.38 | -0.0393 % |
| 4 | 282967.03 | 282703.73 | -0.0931 % |
| 5 | 452747.25 | 452024.87 | -0.1596 % |
| 6 | 660256.41 | 658671.92 | -0.2400 % |
| 7 | 905494.51 | 902464.29 | -0.3346 % |
| 8 | 1188461.54 | 1183188.69 | -0.4437 % |

Mesh convergence of the discrete-ring eigenvalue at n = 2:

| N | p_cr [Pa] | rel error vs ref |
|---|---|---|
| 24 | 55332.72 | -2.2276 % |
| 48 | 56295.65 | -0.5261 % |
| 96 | 56537.88 | -0.0981 % |
| 192 | 56598.53 | +0.0090 % |

Monotone O(1/N^2) convergence (error ratio ≈ 4 per doubling; last step changes sign
because the discretisation error crosses zero between N = 96 and N = 192).

## 4. 结果图

- `mode_curve.png`: p_n vs n on a log axis (analytic vs discrete ring), minimum at n = 2 marked.
- `convergence.png`: |p_cr(N)/ref - 1| vs N on log-log axes with an O(1/N^2) reference slope and the 2 % tolerance line.

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

- The R1 "solver" was the closed form itself; a benchmark comparing it to the same
  closed form is self-fulfilling. R2 therefore provides an independent discretised
  ring eigenvalue; the repository solver remains unchanged (solver fixes are out of
  scope for a verification round).
- One-term energy trap: using Pi = U_bend + p * (area change of a single Fourier
  harmonic) without the O(a^2) mean radial contraction gives n^2 (n^2 - 1) D_eff / R^3
  = 226293.93 Pa at n = 2 (4x high). The discrete model reproduces the correct
  classical result only because its nonlinear segment kinematics and pre-stressed
  equilibrium retain that contraction; any future analytic re-derivation must keep it.
- Mesh limit: discrete ring errors grow with mode number n at fixed N (for N = 192:
  +0.009 % at n = 2 vs -0.444 % at n = 8)
  because higher circumferential modes have fewer segments per wavelength.
- Applicability: long tube (no axial variation, plane strain), thin shell
  (t/R = 1.0 %), linear pre-buckling state. Thick-shell
  (t/R > 0.05) and finite-length shells (edge/axial effects: axial half-wave m >= 1)
  are outside this benchmark's scope.
- Not tested: elastoplastic buckling, ovality imperfection sensitivity, length /
  boundary-condition effects (L/R = 20.0 is treated as infinite).

## 6. 误差判定（是否 < 3 %）

| quantity | rel error | < 3 %? | < 2 % (tol)? |
|---|---|---|---|
| p_cr (discrete ring, N = 192) | 0.0090 % | 是 | 是 |
| p_cr (repo solver, closed form) | 0.0000 % | 是 | 是 |
| p_n mode curve, worst of n = 2..8 (N = 192) | 0.4437 % | 是 | — |

All compared quantities are within 3 % (and within the predeclared 2 % tolerance).
Verdict: **PASS**. Honest note: the repo solver itself contributes no independent
accuracy evidence (it is the formula); the PASS rests on the independent discrete-ring
eigenvalue and the four-way reference re-verification.

## Sensitivity studies

Thickness sweep (n = 2, N = 192, E and R fixed):

| t [m] | ref [Pa] | discrete ring [Pa] | rel error |
|---|---|---|---|
| 0.004 | 28975.82 | 28984.63 | +0.0304 % |
| 0.005 | 56593.41 | 56598.53 | +0.0090 % |
| 0.006 | 97793.41 | 97791.92 | -0.0015 % |
| 0.008 | 231806.59 | 231785.30 | -0.0092 % |

Radius sweep (n = 2, N = 192):

| R [m] | ref [Pa] | discrete ring [Pa] | rel error |
|---|---|---|---|
| 0.4 | 110534.00 | 110530.44 | -0.0032 % |
| 0.5 | 56593.41 | 56598.53 | +0.0090 % |
| 0.6 | 32750.81 | 32759.21 | +0.0256 % |
| 0.8 | 13816.75 | 13826.40 | +0.0698 % |

Young modulus sweep (n = 2, N = 192):

| E [GPa] | ref [Pa] | discrete ring [Pa] | rel error |
|---|---|---|---|
| 200 | 54945.05 | 54950.03 | +0.0090 % |
| 206 | 56593.41 | 56598.53 | +0.0090 % |
| 210 | 57692.31 | 57697.53 | +0.0090 % |

## Reproduction

```
python benchmarks/TP-CYLSHELL-EXT-PRESS/run.py --R 0.5 --t 0.005 --E 206e9 --nu 0.3 --L-over-R 20
```
