# TP-PASTERNAK-POINT - Point load on an infinite ice plate on a two-parameter Pasternak foundation: FEM centre deflection vs Hetenyi/Vlasov-Kerr Green function

**Verdict: PASS** - the BFS plate FEM on a Pasternak foundation reproduces the closed-form
Green-function centre deflection `w(0)` with relative error **0.0010 (0.103 %)**
against the pre-declared reference 0.0443772640 m, i.e. within the `rel_tol = 0.05` gate
(and far below 3 %).

- case: `TP-PASTERNAK-POINT` - Reference re-derived independently of the solver and CONFIRMED: w(0) = Re[P/(2 p...
- mission: `m30118`, round 1
- repro: `python benchmarks/TP-PASTERNAK-POINT/run.py --P 1e+06 --D 4.67587e+08 --kw 10055.2 --gp 2.16834e+06 --h0 0.25`
- entry point (one click): `benchmarks/TP-PASTERNAK-POINT/run.py` (case spec in `case.json`, verdict in `verdict.json`)

## 1. Problem statement and provenance of the reference

The level-ice bending chain of TensorPhysics (`src/tensorphysics/ice_sheet`) rests the ice
sheet on a **Pasternak (two-parameter)** foundation

```
p(x, y) = k_w w - g_p nabla^2 w
```

so the plate equation is `D nabla^4 w - g_p nabla^2 w + k_w w = q(x, y)` (the `-g_p nabla^2 w`
term is the shear-interaction correction that closes `GAP-FEM-P0`; `g_p = 0` degenerates
exactly to Winkler).  For an **infinite** plate under a **point load** `P delta(r)` the
operator factors as `D (lap^2 - m1)(lap^2 - m2)` and the Green function is

```
w(r) = P / (2 pi sqrt(Delta)) [ K_0(b r) - K_0(a r) ],
a = sqrt(m1), b = sqrt(m2), m1,m2 = (g_p +- sqrt(Delta)) / (2 D),
Delta = g_p^2 - 4 D k_w
```

The logarithmic singularities of the two `K_0` terms **cancel** at `r = 0`, so the centre
deflection is finite:

```
w(0) = Re[ P / (2 pi sqrt(Delta)) * ln(a/b) ]
```

(Hetenyi 1946; Kerr 1975 CRREL Report 75-1).  This case is in the **oscillatory regime**
`gamma = g_p / sqrt(D k_w) = 1.0 < 2` (`Delta < 0`, complex-conjugate roots).

**Reference value under test** (center_deflection_w0): **0.0443772640 m**.

The reference was **re-derived independently of the solver before the run** (4-way check) and
needs **no correction**:

| route | w(0) [m] | note |
|---|---|---|
| direct `cmath` closed form | 0.044377263997 | `Re[P/(2 pi sqrt(Delta)) ln(a/b)]`, complex-conjugate roots |
| `pasternak_point_load(r -> 0)` | 0.044377263997 | repo helper, agrees to 1e-12 |
| `pasternak_roots` | gamma = 1.000000 | `Delta = oscillatory`, a = 0.058974 +- 0.034049i |
| Winkler limit `gamma = 0` | 0.057648 | `P l^2 / (8 D)` (classical Hetenyi) |

## 2. Method and implementation

The FEM is the **Bogner-Fox-Schmit (BFS) bicubic Hermite** plate element
(`tensorphysics.ice_sheet.kirchhoff_plate_fem.BFSPlateSolver`) on a **graded** mesh
(`graded_axis_centered`, `h0 = 0.25 m` near the load, domain `L = 200.0 m`).
The Pasternak foundation enters through the element foundation matrix

```
K_f = int k_w N N^T dA  +  int g_p (N,x N,x^T + N,y N,y^T) dA
```

(the `-g_p nabla^2 w` of the Pasternak pressure is the Euler-Lagrange form of
`+ g_p/2 int |grad w|^2 dA`).  The point load is applied as a **force-normalised fan-sector
(full-disc) patch** of radius `Rc = 0.5 m` via `add_fan_load(..., normalize=True)`
so the physical force resultant equals `P` exactly; the centre deflection is read at the
central node.  All edges are free (the domain is ~12 decay lengths, so the boundary is
irrelevant).

## 3. Results

**Gate mesh** (`90x90` BFS, `h0 = 0.25 m`, `Rc = 0.5 m`):

| | w(0) [m] | rel. error |
|---|---|---|
| **FEM** | 0.0443317455 | **0.103 %** |
| **reference** | 0.0443772640 | — |

**Convergence** (n = elements per side, `h0` fixed):

| n | n_dof | w(0) [m] | rel. err [%] | time [s] |
|---|---|---|---|---|
| 90 | 33124 | 0.0443317455 | 0.1026 | 5.2 |
| 60 | 14884 | 0.0443298248 | 0.1069 | 1.7 |
| 80 | 26244 | 0.0443313022 | 0.1036 | 4.3 |
| 100 | 40804 | 0.0443311927 | 0.1038 | 7.8 |
| 120 | 58564 | 0.0443316878 | 0.1027 | 14.2 |

The error is **mesh-stable** (spread < 0.005 % across n = 60..120): the residual is dominated
by the **patch-vs-point** difference (the analytic disc-load centre deflection for
`Rc = 0.5 m` is 0.0443299 m, 0.107 % below the point value), not by mesh resolution.

**Ray profile** (gate mesh, `r/l` in [0.1, 5]): max |FEM - Green| / peak =
**0.083 %**.

## 4. Figures

- `fig_deflection_profile.png` - FEM deflection profile vs the Green function along a ray
  (`r/l` in [0.1, 5]); the two curves are indistinguishable at this scale.
- `fig_convergence.png` - centre-deflection error vs mesh size (n = 60..120), all within the
  5 % tolerance band.
- `fig_deflection_field.png` - 2-D FEM deflection field (near field, `|x|,|y| <= 3 l_char`),
  showing the axisymmetric damped-oscillatory Hetenyi pattern.

## 5. Caveats and limitations

- The FEM applies a **patch** load (Rc = 0.5 m), not a true `delta`; the 0.10 % residual is
  the patch-vs-point difference, which is the *expected* discretisation bias for a
  well-resolved patch.  Shrinking Rc (with a finer mesh) reduces it further.
- The `add_pressure` (non-normalised) path has a load-consistency bias (the Gauss-quadrature
  patch integral does not sum to exactly P); the benchmark uses the **force-normalised**
  `add_fan_load` path, which is the physically correct choice for a point-load benchmark.
- The domain (200 m) is ~12 decay lengths; the free-edge boundary is irrelevant at the
  centre (verified: the ray profile matches the infinite-plate Green function to 0.08 %).
- The reference is quoted to 11 significant digits; the independent cmath evaluation agrees
  to 1.3e-8 (rounding of the quoted value).

## 6. Error judgement

| quantity | FEM | reference | rel. error | < 3 % ? |
|---|---|---|---|---|
| centre deflection w(0) | 0.0443317455 m | 0.0443772640 m | 0.103 % | **YES** |
| ray profile (peak) | — | — | 0.083 % | **YES** |

The gate quantity `w(0)` is **0.103 %** from the reference, well below the 3 %
accuracy bar (and below the 5 % pre-declared tolerance).
