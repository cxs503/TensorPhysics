# TP-POISEUILLE-CHANNEL

Reproduce the primary acceptance case:

```bash
python benchmarks/TP-POISEUILLE-CHANNEL/run.py --nx 4 --ny 41 --tau 0.8 --force 2e-5 --max-steps 200000 --tol 1e-12
```

Run auxiliary diagnostics and the deterministic repeat:

```bash
python benchmarks/TP-POISEUILLE-CHANNEL/run.py --sensitivity
python benchmarks/TP-POISEUILLE-CHANNEL/repeat_check.py
```

Regenerate the paper-style report payload from JSON evidence:

```bash
python benchmarks/TP-POISEUILLE-CHANNEL/generate_report.py --output /tmp/m33330_report.json
```

`run.py` writes `results.json`, `verdict.json`, `profile.csv`, and the primary figure. `--sensitivity` adds `sensitivity.json` and its figure. `repeat_check.py` adds `repeat_check.json`. The primary verdict is independent of the auxiliary diagnostics.
