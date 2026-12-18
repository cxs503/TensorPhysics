# TP-IFORM-CONTOUR

IFORM environmental contour: max H_s on the beta-level contour vs the exact
`F_H^-1(Phi(beta))` anchor and the outside-contour probability `exp(-beta^2/2)`
(Winterstein et al. 1993; DNV-RP-C205 App. 3).

Verified on TensorPhysics `src/tensorphysics/design_sea_state` (Rosenblatt
transform + IFORM contour + reliability-index mapping) — no new solver code.

## Reproduce

```
python benchmarks/TP-IFORM-CONTOUR/run.py
```

~2 s CPU. Emits `results.json` (zero hand-copy source) and `verdict.json`.

## Files

- `case.json` — machine-ingested spec (params, ref list, tolerance)
- `run.py` — one-command reproduction + reference audit + convergence/sensitivity
- `make_figures.py` — regenerates report figures (fig1 contour, fig2 convergence); PNGs are local-only (not committed), run it before `publish_report.py`
- `publish_report.py` — posts the paper-grade report (all numbers injected from JSON)
- `results.json` / `verdict.json` — outputs (round 1, mission 33122)
