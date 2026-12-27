"""Analyze CPU-node full-compute demo results: utilization, effective
efficiency and the wasted-compute ledger.

Reads the orchestrator result.json + util.json time series (and the
single-process run.py records) and produces a comparison table with the
A100 phase-2 numbers (passed in as a JSON file, not hard-coded here).

Usage:
    python3 cpu/analyze.py --results-dir <dir> --a100 <a100.json> --out <out.json>
"""

import argparse
import json
import sys
from pathlib import Path


def load_json(path):
    return json.loads(Path(path).read_text())


def domain_util_mean(util_ts):
    """Mean per-domain utilization from the util.json time series."""
    if not util_ts or "series" not in util_ts:
        return {}
    series = util_ts["series"]
    if not series:
        return {}
    doms = set()
    for s in series:
        doms.update(k for k in s if k != "t")
    means = {}
    for d in sorted(doms, key=int):
        vals = [s.get(d, 0.0) for s in series if d in s]
        means[d] = sum(vals) / len(vals) if vals else 0.0
    return means


def wasted_compute(window_s, n_cores, util_mean):
    """wasted = window * n_cores * (1 - mean_util)."""
    return window_s * n_cores * (1.0 - util_mean)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--a100", type=Path, default=None,
                   help="A100 phase-2 comparison JSON (optional)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-cores", type=int, default=592,
                   help="compute cores on the CPU node")
    args = p.parse_args()

    rd = args.results_dir
    out = {}

    # Orchestrator experiments: result.json + util.json
    for name in ("cpu01", "cpu04", "cpu05"):
        rj = rd / name / "result.json"
        uj = rd / name / "util.json"
        if not rj.exists():
            out[name] = {"missing": True}
            continue
        res = load_json(rj)
        util = load_json(uj) if uj.exists() else {}
        means = domain_util_mean(util)
        n_domains = len(means)
        mean_all = sum(means.values()) / n_domains if n_domains else 0.0
        out[name] = {
            "elapsed_s": res.get("elapsed_s"),
            "n_solves": res.get("n_solves"),
            "n_trains": res.get("n_trains"),
            "n_regen": res.get("n_regen"),
            "eval": res.get("eval"),
            "dofs": res.get("dofs"),
            "n_domains": n_domains,
            "domain_util_mean": {k: round(v, 4) for k, v in means.items()},
            "mean_util": round(mean_all, 4),
            "wasted_compute_core_s": round(
                wasted_compute(res.get("elapsed_s", 0), args.n_cores, mean_all), 1
            ),
            "solves_per_s": round(
                res.get("n_solves", 0) / res.get("elapsed_s", 1), 4
            ),
        }

    # Single-process run.py records
    for name in ("cpu02", "cpu03", "cpu06"):
        rj = rd / (name + ".json")
        if not rj.exists():
            out[name] = {"missing": True}
            continue
        rec = load_json(rj)
        records = rec.get("records", [])
        out[name] = {
            "n_records": len(records),
            "elapsed_s": [r.get("elapsed_s") for r in records],
            "solves": [r.get("solves") for r in records],
            "residual_max": [r.get("residual") for r in records],
        }

    # A100 comparison (if provided)
    if args.a100 and args.a100.exists():
        a = load_json(args.a100)
        out["a100"] = a

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2)[:2000])


if __name__ == "__main__":
    main()
