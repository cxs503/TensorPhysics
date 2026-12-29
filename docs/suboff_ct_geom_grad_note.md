# AG-02 SUBOFF shape-parameter gradient gate — implementation note

TensorPhysics HPC agenda wave-1, item AG-02 (TensorBench
`TP-AD-SUBOFF-CT-GEOM-GRAD`).  This note is the companion to
`docs/research/REPORT_W1-AG-02.md`; it records what was built, where the
numbers live, and how to reproduce.

## What was built

* `tests/gradcheck_kit.py` (extended, existing behaviour untouched):
  * `shape_param_fd_sweep` / `check_shape_param_grad` / `shape_param_grad_max_error`
    -- per-parameter relative error of an AD gradient against a centred finite
    difference, max over parameters and the two relative steps {1e-2, 1e-3};
    the 0/0 cells of the flat appendage axes are defined as 0 (perfect
    agreement), never NaN.
  * `geometry_gate_check` -- Cb, L/B and volume of a voxelised hull against the
    mother geometry with written tolerances (5 % Cb/volume, 1 % L/D by default).
  * `negative_control_check` -- a deliberately-wrong gradient must be caught.
* `tests/test_gradcheck_suboff_geom_grad.py` -- unit tests of the three tools on
  an analytic drag fixture (no solver), including the negative control.
* `tests/test_suboff_ct_geom_grad_lbm_regression.py` -- the delivered LBM
  scope's regression: green when the TensorPhysics AD entry (leaf-tensor
  `r_over_l` normalisation) is used, red when the solver-native
  `suboff_drag_loss` (plain-float normalisation) is used.
* `benchmarks/suboff_ct_geom_grad/` -- the workload (`workload.py`, with
  `--scope` fresh-process and `--part` chunked modes), the pinned run point
  (`pinned.json`), the real-run `metrics.json` and the per-scope evidence under
  `evidence/`.

## Where the numbers live

Every number in the report is read from `metrics.json` and `evidence/*.json`
(zero hand-transcription).  The LBM scope's real run is at `L = 60`,
`n_steps = 4` on the CPU runner: FP64 gradient vs centred FD `7.3e-4`, FP32 vs
the same FP64 reference `7.3e-4`, forward-field `2.7e-6`, geometry gate PASS
(Cb `2.5e-2`, L/D `5.6e-4`, volume `2.4e-2` relative to the calibrated DARPA
SUBOFF).  The FEM and FVM scopes are recorded as missing keys (no SUBOFF
bare-hull drag step function in the pinned repositories).

## Reproduce

```bash
# unit tests (analytic, no solver)
python3 -m pytest tests/test_gradcheck_suboff_geom_grad.py -q

# LBM regression (small lattice, ~1 min)
python3 -m pytest tests/test_suboff_ct_geom_grad_lbm_regression.py -q

# full workload (all scopes; the LBM scope is the ~8-min one)
python3 benchmarks/suboff_ct_geom_grad/workload.py --scope all
```

The workload prepends the pinned sibling checkouts (`/root/tensor-ecosystem/...`)
to `sys.path` so it runs against the pinned commits, not whatever is installed
in site-packages.
