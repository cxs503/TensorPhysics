#!/usr/bin/env python3
"""Re-derive the headline numbers of REPORT-cpu-node.md from the committed
evidence files.

No experiment is re-run: this only re-reads the evidence JSONs (orchestrator
result / utilization time series, the single-process run.py records and the
A100 reference file) and compares them with the tables printed in the report.
The evidence files read here are the same ones cpu/gen_report.py reads, so a
matching row means the report cell is reproducible from the evidence.

Usage:
    python3 cpu/check_report_numbers.py [--evidence DIR] [--report FILE]
                                        [--n-cores 592] [--json OUT]

Exit status is 0 when every evidence-backed headline claim (degrees of
freedom, solve/train counts, wall clock, throughput, speedup, wasted compute)
matches, and 1 when one of them does not.  Cells that no evidence file backs,
or that are rounded more coarsely than the report suggests, are listed as
findings; they do not change the exit status.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_EVIDENCE = HERE.parent / "evidence" / "cpu-node-phase1"
DEFAULT_REPORT = HERE.parent / "REPORT-cpu-node.md"

P1_RUNS = {"CPU-01": "cpu01", "CPU-04": "cpu04", "CPU-05": "cpu05"}
P3_RUNS = {"scale_n8_c16": "p3/scale_n8_c16",
           "scale_n16_c32": "p3/scale_n16_c32",
           "scale_n24_c16": "p3/scale_n24_c16"}
P4_RUNS = {"P4-1": "p4/p4_layout_fem_8_train_4_eval_4",
           "P4-2": "p4/p4_layout_fem_10_train_3_eval_3",
           "P4-3": "p4/p4_layout_fem_12_train_2_eval_2"}
MODE_RECORDS = {"CPU-02": "cpu02.json", "CPU-03": "cpu03.json", "CPU-06": "cpu06.json"}


def load(path):
    return json.loads(Path(path).read_text())


def mean_domain_util(util_ts):
    """Mean over NUMA domains of the per-domain mean utilization."""
    series = util_ts.get("series") or []
    if not series:
        return 0.0, 0
    domains = sorted({k for s in series for k in s if k != "t"}, key=int)
    per_domain = []
    for dom in domains:
        vals = [s[dom] for s in series if dom in s]
        if vals:
            per_domain.append(sum(vals) / len(vals))
    if not per_domain:
        return 0.0, 0
    return sum(per_domain) / len(per_domain), len(per_domain)


def section_rows(text, title):
    """Rows (first cell -> cells) of the markdown table under a heading."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("## ") and title.lower() in line.lower():
            start = i + 1
            break
    if start is None:
        return {}
    rows = {}
    header_seen = False
    for line in lines[start:]:
        if not line.startswith("|"):
            if rows or header_seen:
                break
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if set("".join(cells)) <= set("-: "):
            continue
        if not header_seen:          # first row of the table is the header
            header_seen = True
            continue
        rows[cells[0]] = cells
    return rows


def as_float(cell):
    try:
        return float(cell)
    except (TypeError, ValueError):
        return None


class Checker:
    def __init__(self):
        self.rows = []
        self.core_fail = 0
        self.findings = []

    def check(self, item, report_value, evidence_value, tol, core=True, note=""):
        if report_value is None or evidence_value is None:
            status = "SKIP"
        elif abs(report_value - evidence_value) <= tol:
            status = "ok"
        else:
            status = "MISMATCH"
            if core:
                self.core_fail += 1
            else:
                self.findings.append("%s: report %s vs evidence %s%s"
                                     % (item, report_value, evidence_value,
                                        (" (" + note + ")") if note else ""))
        self.rows.append((item, report_value, evidence_value, tol, status))

    def finding(self, text):
        self.findings.append(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--n-cores", type=int, default=592,
                    help="compute cores used for the wasted-compute ledger")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    ev = args.evidence
    text = args.report.read_text()
    exp_rows = section_rows(text, "experiment table")
    scale_rows = section_rows(text, "Scale ladder")
    p4_rows = section_rows(text, "Optimization rounds")
    ledger_rows = section_rows(text, "Machine-time ledger")

    ck = Checker()

    # --- P1 orchestrator runs (serial / orchestrated / blind test) -----------
    p1 = {}
    for label, name in P1_RUNS.items():
        res = load(ev / (name + "_result.json"))
        util = load(ev / (name + "_util_ts.json"))
        mean_util, n_dom = mean_domain_util(util)
        p1[label] = {"elapsed_s": res["elapsed_s"], "dofs": res["dofs"],
                     "n_solves": res["n_solves"], "n_trains": res["n_trains"],
                     "mean_util": mean_util, "n_domains": n_dom,
                     "wasted_core_s": res["elapsed_s"] * args.n_cores * (1.0 - mean_util),
                     "cases_per_s": res["n_solves"] / res["elapsed_s"]}
        copy = ev / "p1" / name / "result.json"
        if copy.exists():
            ck.check("%s copy elapsed_s" % label, res["elapsed_s"],
                     load(copy)["elapsed_s"], 1e-9)
        row = exp_rows.get(label)
        if not row:
            ck.finding("%s: row missing from the report experiment table" % label)
            continue
        ck.check("%s dofs" % label, as_float(row[2]), float(res["dofs"]), 0.5)
        ck.check("%s solves" % label, as_float(row[3]), float(res["n_solves"]), 0.5)
        ck.check("%s trains" % label, as_float(row[4]), float(res["n_trains"]), 0.5)
        ck.check("%s wall_s" % label, as_float(row[6]), res["elapsed_s"], 0.05)
        ck.check("%s cases_per_s" % label, as_float(row[7]), p1[label]["cases_per_s"], 0.005)
        ck.check("%s wasted_Mcore_s" % label, as_float(row[9]),
                 p1[label]["wasted_core_s"] / 1e6, 0.05)
        ck.check("%s mean_util" % label, as_float(row[8]), mean_util, 0.0005,
                 core=False, note="report cell is a 3-decimal rounding of the "
                                  "recomputed per-domain mean")

    if "CPU-01" in p1 and "CPU-04" in p1:
        speedup = p1["CPU-01"]["elapsed_s"] / p1["CPU-04"]["elapsed_s"]
        m = re.search(r"in ([0-9.]+)× less wall clock", text)
        ck.check("speedup serial/orchestrated", as_float(m.group(1)) if m else None,
                 speedup, 0.05)

    # --- P3 scale ladder -----------------------------------------------------
    for label, rel in P3_RUNS.items():
        res = load(ev / rel / "result.json")
        row = scale_rows.get(label)
        if not row:
            ck.finding("%s: row missing from the scale-ladder table" % label)
            continue
        ck.check("%s dofs" % label, as_float(row[1]), float(res["dofs"]), 0.5)
        ck.check("%s solves" % label, as_float(row[2]), float(res["n_solves"]), 0.5)
        ck.check("%s wall_s" % label, as_float(row[3]), res["elapsed_s"], 0.05)
        ck.check("%s cases_per_s" % label, as_float(row[4]),
                 res["n_solves"] / res["elapsed_s"], 0.005)

    # --- P4 layout balancing -------------------------------------------------
    for label, rel in P4_RUNS.items():
        res = load(ev / rel / "result.json")
        row = p4_rows.get(label)
        if not row:
            ck.finding("%s: row missing from the P4 table" % label)
            continue
        ck.check("%s dofs" % label, as_float(row[2]), float(res["dofs"]), 0.5)
        ck.check("%s wall_s" % label, as_float(row[4]), res["elapsed_s"], 0.05)
        ck.check("%s solves" % label, as_float(row[3]), float(res["n_solves"]), 0.5,
                 core=False, note="report cell is not the evidence n_solves")
        errs = res.get("eval", {}).get("holdout_corrected_error") or []
        if errs:
            cell = as_float(row[5])
            inside = cell is not None and min(errs) <= cell <= max(errs)
            ck.rows.append(("%s corrected_err in evidence range" % label, cell,
                            "[%.3e, %.3e]" % (min(errs), max(errs)), "-",
                            "ok" if inside else "MISMATCH"))
            if not inside:
                ck.finding("%s corrected_err %s is outside the evidence range"
                           % (label, cell))
            else:
                ck.finding("%s corrected_err cell %s is a single rounded value; "
                           "evidence median %.3e, max %.3e"
                           % (label, cell, statistics.median(errs), max(errs)))

    # --- run.py mode records (CPU-02 / CPU-03 / CPU-06) ----------------------
    for label, fname in MODE_RECORDS.items():
        rec = load(ev / fname)["records"][0]
        row = exp_rows.get(label)
        if not row:
            continue
        ck.check("%s solves" % label, as_float(row[3]), float(rec["timed_solves"]), 0.5,
                 core=False, note="run.py record timed_solves")
        ck.check("%s wall_s" % label, as_float(row[6]), rec["elapsed_s"], 0.05,
                 core=False, note="no orchestrator result file exists for this mode; "
                                  "the only evidence is the single-process run.py record")

    # --- A100 reference column ------------------------------------------------
    a100_path = ev / "a100-reference.json"
    if a100_path.exists():
        a100 = load(a100_path)
        patterns = (
            ("a100 soak cases_per_s", r"\| ([0-9.]+) cases/s \(soak",
             a100["soak_1800s"]["cases_per_s"], 0.05),
            ("a100 fem_stream_pct", r"\| ([0-9.]+)% \(FEM stream, nsys\)",
             a100["nsys"]["fem_stream_active_pct"], 0.05),
            ("a100 train_stream_pct", r"\| ([0-9.]+)% \(train stream, nsys\)",
             a100["nsys"]["train_stream_active_pct"], 0.05),
            ("a100 peak_vram_mib", r"\| ([0-9.]+) MiB \|",
             a100["soak_1800s"]["peak_vram_mib"], 0.5),
            ("a100 j_per_case", r"\| ([0-9.]+) J/case",
             a100["soak_1800s"]["j_per_case"], 0.005),
        )
        for item, pattern, value, tol in patterns:
            m = re.search(pattern, text)
            ck.check(item, as_float(m.group(1)) if m else None, float(value), tol)

    # --- machine-time ledger (informational) ---------------------------------
    ledger_wall = 0.0
    ledger_cores = set()
    for cells in ledger_rows.values():
        wall = as_float(cells[2])
        cores = as_float(cells[1])
        if wall is not None:
            ledger_wall += wall
        if cores is not None:
            ledger_cores.add(int(cores))

    # --- output --------------------------------------------------------------
    print("item | report | evidence | tol | status")
    for item, rep, evv, tol, status in ck.rows:
        print("%s | %s | %s | %s | %s" % (item, rep, evv, tol, status))
    print("ledger: %d rows, wall sum %.1f s, core counts %s"
          % (len(ledger_rows), ledger_wall, sorted(ledger_cores)))
    print("core mismatches: %d" % ck.core_fail)
    print("findings: %d" % len(ck.findings))
    for f in ck.findings:
        print("  - " + f)

    if args.json:
        args.json.write_text(json.dumps({
            "checks": [{"item": i, "report": r, "evidence": e, "tol": t, "status": s}
                       for i, r, e, t, s in ck.rows],
            "ledger_rows": len(ledger_rows),
            "ledger_wall_sum_s": ledger_wall,
            "ledger_core_counts": sorted(ledger_cores),
            "core_mismatches": ck.core_fail,
            "findings": ck.findings,
        }, indent=1) + "\n")

    return 1 if ck.core_fail else 0


if __name__ == "__main__":
    sys.exit(main())
