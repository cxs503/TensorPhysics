"""Local evidence viewer and fail-closed A100 paired-run verifier."""

import argparse
import csv
import hashlib
import html
import json
import re
import time
from collections import deque
from pathlib import Path
from statistics import median

import numpy as np


def esc(value):
    return html.escape(str(value))


def archive(root, r):
    name = r["raw_fields"]
    if not name or Path(name).name != name or (root / name).is_symlink():
        raise ValueError("missing local field archive")
    with np.load(root / name, allow_pickle=False) as f:
        data = [
            f[k]
            for k in (
                "parameters",
                "displacement",
                "holdout_parameters",
                "holdout_truth",
                "holdout_prediction",
            )
        ]
    p, u, q, t, y = data
    if any(not np.isfinite(x).all() or x.dtype != np.float64 for x in data):
        raise ValueError("invalid full-precision fields")
    if (
        p.shape != (r["cases"], 5)
        or u.shape != (r["cases"], r["dofs"])
        or q.shape != (len(t), 5)
        or t.shape != (len(r["holdout_relative_l2"]), r["dofs"])
        or y.shape != t.shape
        or len(q) == 0
    ):
        raise ValueError("inconsistent fields")
    if len(np.unique(np.vstack((p, q)), axis=0)) != len(p) + len(q):
        raise ValueError("overlapping or duplicate cases")
    if hashlib.sha256(p.tobytes() + u.tobytes()).hexdigest() != r["data_sha256"]:
        raise ValueError("field digest mismatch")
    if np.any(np.linalg.norm(t, axis=1) <= 0) or np.any(np.linalg.norm(u, axis=1) <= 0):
        raise ValueError("zero reference")
    errors = np.linalg.norm(t - y, axis=1) / np.linalg.norm(t, axis=1)
    if not np.allclose(errors, r["holdout_relative_l2"], rtol=1e-6, atol=1e-12):
        raise ValueError("holdout error does not match raw fields")
    return p, u, q, t, errors


def check_pair(root, a, b):
    keys = (
        "seed",
        "mesh",
        "group",
        "fem_batch",
        "model",
        "check_every",
        "width",
        "steps_per_group",
        "cases",
        "timed_solves",
        "train_steps",
        "hardware",
        "device_uuid",
        "torch",
        "training_precision",
        "fem_pin",
        "holdout_seed",
    )
    layout = a.get("fem_layout", "split")
    if (
        layout not in ("split", "packed")
        or layout != b.get("fem_layout", "split")
        or a["mode"] != "03"
        or b["mode"] != "04"
        or a.get("acceptance_mode") != b.get("acceptance_mode")
        or any(a[k] != b[k] for k in keys)
    ):
        raise ValueError("different workloads")
    for r in (a, b):
        steps = ((r["cases"] + r["group"] - 1) // r["group"]) * r["steps_per_group"]
        if (
            not 0 <= r["max_relative_residual"] <= 1e-8
            or r["train_steps"] != steps
            or steps <= 0
            or r["timed_solves"] != r["cases"]
            or not 0 < r["elapsed_s"] < float("inf")
            or len(r["holdout_corrected_error"]) != len(r["holdout_relative_l2"])
            or not all(0 <= x <= 1e-7 for x in r["holdout_corrected_error"])
        ):
            raise ValueError("invalid work, time, or convergence")
    pa, ua, qa, ta, ea = archive(root, a)
    pb, ub, qb, tb, eb = archive(root, b)
    if not np.array_equal(pa, pb) or not np.array_equal(qa, qb):
        raise ValueError("parameters differ")
    for x, y in ((ua, ub), (ta, tb)):
        if np.max(np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)) > 1e-7:
            raise ValueError("physical fields differ")
    if not np.allclose(ea, eb, rtol=0.05, atol=0.005):
        raise ValueError("holdout quality differs")
    return (a.get("acceptance_mode"),) + tuple(a[k] for k in keys) + (layout,)


def telemetry(root, uuid):
    path = root / "telemetry.csv"
    if not path.is_file():
        return ""
    with path.open() as f:
        window = deque(
            (
                line
                for line in csv.reader(f)
                if len(line) == 7 and line[1].strip().startswith("GPU-")
            ),
            maxlen=200,
        )
    devices = {line[1].strip() for line in window}
    if not uuid and len(devices) == 1:
        uuid = devices.pop()
    rows = [r for r in window if r[1].strip() == uuid]
    if not rows:
        return ""
    now, _, power, busy, membusy, used, temp = rows[-1]
    return f"<h2>Board telemetry</h2><p>{esc(now)} · {esc(uuid)}</p><p>{esc(power)} &nbsp; GPU busy {esc(busy)} &nbsp; Memory busy {esc(membusy)} &nbsp; Allocated {esc(used)} &nbsp; {esc(temp)} °C</p>"


def render(root, watch=False):
    rows = []
    pairs = {}
    notes = []
    plan = None
    soak = None
    trace = {}
    uid = None
    for path in sorted(root.glob("*.json")):
        if path.name.startswith(("ncu-", "profiled")):
            continue
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            continue
        if path.name == "trace-overlap.json":
            trace = payload
            continue
        if payload.get("schema") not in ("tensor-a100-demo/1", "tensor-a100-demo/2"):
            continue
        if "tuning" in payload:
            plan = payload["tuning"]
        if "soak" in payload:
            soak = payload["soak"]
        for r in payload["records"]:
            if r.get("schema") == "tensor-cpu-wc/1" or r.get("mode") == "cpu-work-conserving":
                continue  # CPU-node records are rendered by cpu_render below
            uid = uid or r.get("device_uuid")
            rows.append((path.name, r))
            match = re.fullmatch(r"pair-(\d+)-(03|04)\.json", path.name)
            if match and payload["schema"] == "tensor-a100-demo/2":
                pairs.setdefault(match[1], {})[match[2]] = r
    ratios = []
    config = None
    matched_mode = None
    for i, pair in pairs.items():
        if set(pair) != {"03", "04"}:
            notes.append("Pair " + i + " incomplete")
            continue
        a, b = pair["03"], pair["04"]
        try:
            identity = check_pair(root, a, b)
            mode = a.get("acceptance_mode", "strict-80g")
            if not a["device"].startswith("cuda") or "A100" not in a["hardware"]:
                continue
            if mode == "strict-80g" and "SXM" not in a["hardware"]:
                continue
            if config is not None and identity != config:
                raise ValueError("configuration changed between pairs")
            config = identity
            matched_mode = mode
            ratios.append(a["elapsed_s"] / b["elapsed_s"])
        except (OSError, KeyError, ValueError, TypeError) as exc:
            notes.append(f"Pair {i} excluded · {exc}")
    ratio = f"{median(ratios):.3f}×" if ratios and not notes else "Unverified"
    overlap = "Unverified"
    if trace.get("status") == "measured":
        overlap = f"{100 * trace['overlap_fraction_shorter']:.2f}%"
    elif trace.get("reason"):
        notes.append(trace["reason"])
    if (root / "profile-errors.txt").exists():
        notes.append("Profiling incomplete. Inspect profile-errors.txt.")
    cells = []
    for name, r in rows[-100:]:
        ms = r["elapsed_s"] * 1000
        rate = r["timed_solves"] / r["elapsed_s"] if r["timed_solves"] else None
        cold = sum(r["holdout_cold_iterations"])
        warm = (
            sum(r["holdout_warm_iterations"]) if r["holdout_warm_iterations"] else None
        )
        snap = sum(r["snapshot_only"]["iterations"]) if r.get("snapshot_only") else None
        hold = max(r["holdout_relative_l2"]) if r["holdout_relative_l2"] else None
        values = [
            name,
            r["mode"],
            r["dofs"],
            r.get("fem_batch", "—"),
            r.get("fem_layout", "split"),
            r["timed_solves"],
            r["train_steps"],
            f"{ms:.1f}",
            f"{rate:.2f}" if rate else "—",
            f"{r['max_relative_residual']:.2e}",
            f"{hold:.2e}" if hold is not None else "—",
            cold,
            warm,
            snap,
            f"{r['peak_allocated_bytes'] / 2**30:.2f}"
            if r["peak_allocated_bytes"] is not None
            else "—",
            f"{r['energy_j']:.2f}" if r.get("energy_j") is not None else "—",
        ]
        cells.append(
            "<tr>"
            + "".join(
                "<td>" + esc(v if v is not None else "—") + "</td>" for v in values
            )
            + "</tr>"
        )
    files = (
        "telemetry.csv",
        "overlap.nsys-rep",
        "timeline.nsys-rep",
        "trace-overlap.json",
        "overlap.sqlite",
        "nsys-stats.txt",
        "available-metrics.txt",
        "ncu-01.ncu-rep",
        "ncu-02.ncu-rep",
        "profile-errors.txt",
        "gpu.txt",
        "env.txt",
    )
    links = " ".join(f'<a href="{n}">{n}</a>' for n in files if (root / n).is_file())
    hardware = ", ".join(sorted({r["hardware"] for _, r in rows})) or "Awaiting results"
    if matched_mode == "explore-40g":
        hardware += " · 探索模式（40GB 探索结果，不构成 80GB 验收）"
    headers = [
        "Run",
        "Mode",
        "DOF",
        "Batch",
        "Stiffness layout",
        "Solves",
        "Updates",
        "ms",
        "Cases/s",
        "Residual",
        "Max L₂",
        "Cold CG",
        "Hybrid CG¹",
        "Snapshots",
        "GiB",
        "J",
    ]
    cards = [
        ("Serial ÷ parallel", ratio),
        ("Matched A100 pairs", len(ratios)),
        ("Overlap / shorter stream", overlap),
        ("Selected FEM batch", plan["selected_fem_batch"] if plan else "—"),
        ("Selected layout", plan.get("selected_fem_layout", "split") if plan else "—"),
    ]
    page = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
    <title>Tensor A100 · Workload evidence</title><style>
    *{box-sizing:border-box}body{margin:0;padding:clamp(16px,3vw,48px);background:#f3f6f8;color:#153341;font:15px system-ui}
    h1{font-size:clamp(23px,3vw,35px);margin:0 0 6px}h2{font-size:19px;margin:28px 0 8px}
    p{margin:4px 0 14px;line-height:1.6;color:#466170}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:12px;margin:22px 0}
    article,.scroll{background:white;border:1px solid #d6e2e5;border-radius:10px}article{padding:18px}
    strong{display:block;font-size:26px;color:#00675b;margin-top:8px}.scroll{overflow:auto;max-height:60vh}
    table{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:12px;white-space:nowrap;border-bottom:1px solid #e6eef0}
    th{background:#163a49;color:white;position:sticky;top:0}td:first-child{text-align:left}a{display:inline-block;margin:6px 15px 0 0;color:#00675b}li{color:#923a22}
    </style>"""
    if watch:
        page += '<meta http-equiv="refresh" content="5">'
    page += f"<h1>Tensor A100 · Workload evidence</h1><p>{esc(hardware)}</p><section>"
    page += (
        "".join(
            f"<article>{esc(k)}<strong>{esc(v)}</strong></article>" for k, v in cards
        )
        + "</section>"
    )
    page += "<p>03 and 04 use the same work. Timing and measured kernel overlap are separate observations. CPU runs provide numerical checks only.</p>"
    if notes:
        page += "<ul>" + "".join("<li>" + esc(n) + "</li>" for n in notes) + "</ul>"
    page += telemetry(root, uid)
    if soak:
        page += f"<h2>Online training</h2><p>{soak['updates']:,} cumulative updates · {soak['timed_s']:.1f} / {soak['requested_s']:.1f} timed seconds</p>"
    page += (
        "<h2>Completed measurements</h2><div class=scroll><table><thead><tr>"
        + "".join("<th>" + h + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(cells)
        + "</tbody></table></div>"
    )
    page += cpu_render(root)
    page += "<p>Latest 100 records. ¹ Learned warm start, including snapshots when enabled. CG totals cover the holdout set. GiB measures peak PyTorch allocation. J measures whole-board energy.</p>"
    if links:
        page += "<h2>Hardware evidence</h2>" + links
    tmp = root / ("live.tmp" if watch else "report.tmp")
    tmp.write_text(page + "</html>")
    tmp.replace(root / "dashboard.html")
    return len(ratios) if ratio != "Unverified" else 0




def cpu_render(root):
    """Render the CPU-node full-compute results (tensor-cpu-wc/1 schema) as a
    separate table. Only compares within the same hardware (CPU node); the
    A100 table above is the GPU-side evidence."""
    rows = []
    for path in sorted(root.glob("*.json")):
        if path.name.startswith(("ncu-", "profiled", "a100-")):
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("schema") not in ("tensor-cpu-wc/1", "tensor-a100-demo/2"):
            continue
        for r in payload.get("records", []):
            if r.get("schema") == "tensor-cpu-wc/1" or r.get("mode") == "cpu-work-conserving":
                rows.append((path.name, r))
    if not rows:
        return ""
    cells = []
    for name, r in rows:
        util = r.get("util_summary", {})
        means = [v.get("mean", 0.0) for v in util.values() if isinstance(v, dict)]
        mean_util = sum(means) / len(means) if means else 0.0
        n_cores = 592
        wasted = r.get("elapsed_s", 0) * n_cores * (1.0 - mean_util)
        eval_res = r.get("eval") or {}
        hold = max(eval_res.get("holdout_relative_l2", [0])) if eval_res.get("holdout_relative_l2") else None
        corr = max(eval_res.get("holdout_corrected_error", [0])) if eval_res.get("holdout_corrected_error") else None
        values = [
            name,
            r.get("mode", "—"),
            r.get("dofs", "—"),
            r.get("n_solves", "—"),
            r.get("n_trains", "—"),
            r.get("n_regen", "—"),
            f"{r.get('elapsed_s', 0):.1f}",
            f"{r.get('n_solves', 0) / max(r.get('elapsed_s', 1), 1e-9):.2f}",
            f"{mean_util:.3f}",
            f"{wasted / 1e6:.1f}",
            f"{hold:.2e}" if hold is not None else "—",
            f"{corr:.2e}" if corr is not None else "—",
        ]
        cells.append(
            "<tr>" + "".join("<td>" + esc(v if v is not None else "—") + "</td>" for v in values) + "</tr>"
        )
    headers = ["Run", "Mode", "DOF", "Solves", "Trains", "Regen", "s", "Cases/s",
               "Mean util", "Wasted (M core·s)", "Max L₂", "Corrected err"]
    return (
        "<h2>CPU node · full-compute (work-conserving)</h2>"
        "<p>Same-hardware comparison only. Wasted = window × 592 cores × (1 − mean util). "
        "A100 numbers are in the table above and are not mixed into this CPU table.</p>"
        "<div class=scroll><table><thead><tr>"
        + "".join("<th>" + h + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(cells)
        + "</tbody></table></div>"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--require-pairs", type=int, default=0)
    args = p.parse_args()
    while True:
        count = render(args.root, args.watch)
        if not args.watch:
            break
        time.sleep(5)
    if count < args.require_pairs:
        raise SystemExit("not enough equivalent A100 pairs")
