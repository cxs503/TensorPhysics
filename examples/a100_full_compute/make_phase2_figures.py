"""Generate the phase-2 compute-dashboard figures from raw evidence JSON.

Every number is read from the evidence files (zero hand-copy). Usage:

    python make_phase2_figures.py <evidence-root> --out <figure-dir>

<evidence-root> contains round directories (round1, round2, ...) each with
profile.sh output subdirectories (small/med/...) and suboff09 JSON files.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_records(root):
    """Yield (round, subdir, filename, record) for all demo records."""
    out = []
    for path in sorted(root.glob("round*/*/*.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or "records" not in payload:
            continue
        for r in payload["records"]:
            out.append((path.parent.parent.name, path.parent.name, path.name, r))
    return out


def paired_ratios(records):
    """Serial/parallel ratios per (round, subdir) from 03/04 pairs."""
    pairs = {}
    for rnd, sub, name, r in records:
        m = re.fullmatch(r"pair-(\d+)-(03|04)\.json", name)
        if not m:
            continue
        pairs.setdefault((rnd, sub, m.group(1)), {})[m.group(2)] = r
    rows = []
    for (rnd, sub, i), d in sorted(pairs.items()):
        if set(d) != {"03", "04"}:
            continue
        rows.append(
            {
                "round": rnd,
                "sub": sub,
                "pair": i,
                "ratio": d["03"]["elapsed_s"] / d["04"]["elapsed_s"],
                "serial_s": d["03"]["elapsed_s"],
                "parallel_s": d["04"]["elapsed_s"],
            }
        )
    return rows


def fig_speedup(records, out):
    rows = paired_ratios(records)
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rnd in sorted({r["round"] for r in rows}):
        for sub in sorted({r["sub"] for r in rows if r["round"] == rnd}):
            vals = [r["ratio"] for r in rows if r["round"] == rnd and r["sub"] == sub]
            xs = np.arange(len(vals))
            ax.bar(xs + 0.2 * (sub == sorted({s for s in {r['sub'] for r in rows if r['round']==rnd}})[1] if len({s for s in {r['sub'] for r in rows if r['round']==rnd}}) > 1 else 0), vals, label=f"{rnd}/{sub}", width=0.8)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_ylabel("serial / parallel (paired)")
    ax.set_xlabel("pair index")
    ax.set_title("Scheduling speedup: FP64 FEM + BF16 training (03 vs 04)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "speedup-by-pair.png", dpi=140)
    plt.close(fig)
    return rows


def fig_throughput_ladder(records, out):
    """Cases/s vs mesh size across the scale ladder."""
    pts = []
    for rnd, sub, name, r in records:
        if name.startswith("pair-1-03") or name == "mode-01.json":
            rate = r["timed_solves"] / r["elapsed_s"] if r["timed_solves"] else None
            if rate:
                pts.append((rnd, sub, r["mesh"], rate, r["dofs"]))
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rnd in sorted({p[0] for p in pts}):
        sel = sorted((p for p in pts if p[0] == rnd), key=lambda p: p[2])
        ax.plot(
            [p[2] for p in sel],
            [p[3] for p in sel],
            "o-",
            label=f"{rnd} ({'/'.join(p[1] for p in sel)})",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mesh n (per side)")
    ax.set_ylabel("accepted cases / s")
    ax.set_title("FEM throughput vs problem size (explore-40g)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "throughput-ladder.png", dpi=140)
    plt.close(fig)
    return pts


def fig_suboff_precision(root, out):
    """A100-09: paired time and gradient error per VJP precision."""
    data = None
    cands = sorted(root.glob("round*/suboff09*.json"))
    for cand in cands:
        d = json.loads(cand.read_text())
        if data is None or d.get("L", 0) >= data.get("L", 0):
            data = d
    if data is None:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    modes = data["modes"]
    med = [data["summary"][m]["median_s"] for m in modes]
    a1.bar(modes, med, color=["#163a49", "#00675b", "#923a22"][: len(modes)])
    a1.set_ylabel("median total s (forward+backward)")
    a1.set_title(f"A100-09 L={data['L']} steps={data['steps']} (explore-40g)")
    for i, m in enumerate(modes):
        a1.text(i, med[i], f"{med[i]:.2f}", ha="center", va="bottom", fontsize=8)
    errs = [data["summary"][m]["worst_vs_fd"] for m in modes]
    a2.bar(modes, errs, color=["#163a49", "#00675b", "#923a22"][: len(modes)])
    a2.set_yscale("log")
    a2.axhline(1e-5, color="k", ls="--", lw=0.8)
    a2.axhline(1e-2, color="r", ls="--", lw=0.8)
    a2.set_ylabel("worst |grad/FD - 1| (log)")
    a2.set_title("shape-gradient error vs finite differences")
    for i, m in enumerate(modes):
        a2.text(i, errs[i], f"{errs[i]:.1e}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "suboff-precision.png", dpi=140)
    plt.close(fig)
    return data


def fig_power(root, out):
    """Board power timeline from telemetry.csv of the latest round."""
    cands = sorted(root.glob("round*/*/telemetry.csv"))
    if not cands:
        return None
    path = cands[-1]
    t0 = None
    ts, pw, busy = [], [], []
    with path.open() as f:
        for row in csv.reader(f):
            if len(row) != 7 or not row[1].strip().startswith("GPU-"):
                continue
            def _f(x):
                return float(x.split()[0])

            try:
                t = _f(row[2])
                p = _f(row[3])
                u = _f(row[4])
            except (ValueError, IndexError):
                continue
            if t0 is None:
                t0 = t
            ts.append(t - t0)
            pw.append(p)
            busy.append(u)
    if not ts:
        return None
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    a1.plot(ts, pw, lw=0.8, color="#163a49")
    a1.set_ylabel("board power (W)")
    a1.set_title(f"Board telemetry · {path.parent.name}")
    a2.plot(ts, busy, lw=0.8, color="#923a22")
    a2.set_ylabel("GPU busy (%)")
    a2.set_xlabel("s")
    fig.tight_layout()
    fig.savefig(out / "power-timeline.png", dpi=140)
    plt.close(fig)
    return {"file": str(path), "mean_w": float(np.mean(pw)), "peak_w": float(np.max(pw))}


def fig_overlap(root, out):
    """Stream activity from trace-overlap.json (nsys-derived)."""
    rows = []
    for cand in sorted(root.glob("round*/*/trace-overlap.json")):
        d = json.loads(cand.read_text())
        rows.append((cand.parent.parent.name, d))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    labels, vals = [], []
    for rnd, d in rows:
        if d.get("status") != "measured":
            continue
        labels.append(rnd)
        vals.append(100 * d["overlap_fraction_shorter"])
    if not vals:
        plt.close(fig)
        return None
    ax.bar(labels, vals)
    ax.set_ylabel("overlap / shorter stream (%)")
    ax.set_title("Measured kernel overlap (nsys timeline)")
    fig.tight_layout()
    fig.savefig(out / "stream-overlap.png", dpi=140)
    plt.close(fig)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = load_records(args.root)
    made = {}
    made["speedup"] = fig_speedup(records, args.out)
    made["ladder"] = fig_throughput_ladder(records, args.out)
    made["suboff"] = fig_suboff_precision(args.root, args.out)
    made["power"] = fig_power(args.root, args.out)
    made["overlap"] = fig_overlap(args.root, args.out)
    summary = {
        k: (v is not None) for k, v in made.items()
    }
    (args.out / "figures-status.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
