"""Measure two application streams in a read-only Nsight Systems SQLite export.

See https://docs.nvidia.com/nsight-systems/AnalysisGuide/ for CUPTI correlation,
globalTid and NVTX range fields. Kernel time says nothing about instruction mix.
"""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

FEM, TGV, TRAIN, WINDOW = "FP64_FEM", "FP64_TGV", "BF16_TRAIN", "A100_MEASURE"
SCHEMAS = {
    FEM: "tensorphysics.a100.stream-overlap/1",
    TGV: "tensorphysics.a100.tgv-stream-overlap/1",
}


def union_length(intervals):
    """Length of a union of half-open integer intervals, counting overlaps once."""
    total, right = 0, None
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("negative interval")
        if right is None or start >= right:
            total += end - start
            right = end
        elif end > right:
            total += end - right
            right = end
    return total


def _measure(db, solver_range=FEM):
    # PyTorch normally emits literal NVTX strings. Some NVTX versions register
    # strings instead. Only a complete push/pop range defines a valid window.
    cols = {row[1] for row in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
    if not cols:
        raise ValueError("missing NVTX_EVENTS")
    if "textId" in cols:
        ranges = """SELECT n.start,n.end,n.globalTid,coalesce(nullif(n.text,''),s.value)
                    FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId"""
    else:
        ranges = "SELECT n.start,n.end,n.globalTid,n.text FROM NVTX_EVENTS n"
    rows = list(db.execute(ranges + " WHERE n.eventType=59 AND n.end>n.start"))
    windows = [(start, end, tid) for start, end, tid, name in rows if name == WINDOW]
    if len(windows) != 1:
        raise ValueError("expected exactly one complete A100_MEASURE range")
    start, end, tid = windows[0]
    pid = (tid >> 24) << 24
    by_thread = defaultdict(list)
    for lo, hi, thread, name in rows:
        if (
            name in (solver_range, TRAIN)
            and start <= lo < hi <= end
            and thread >> 24 == pid >> 24
        ):
            by_thread[thread].append((lo, hi, name))

    # Join GPU activity to the *launching thread's* range, never compare kernel
    # timestamps to CPU subranges. Autograd may launch from a helper thread.
    # The demo reserves one distinct stream per role throughout this window.
    labels = {solver_range: set(), TRAIN: set()}
    tables = {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    for api in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if api not in tables:
            continue
        sql = f"""SELECT r.start,r.end,r.globalTid,k.streamId
                  FROM {api} r JOIN CUPTI_ACTIVITY_KIND_KERNEL k
                    ON k.correlationId=r.correlationId
                  WHERE k.globalPid=? AND r.start>=? AND r.end<=?
                    AND k.start>=? AND k.end<=? AND k.correlationId>0"""
        for lo, hi, thread, stream in db.execute(sql, (pid, start, end, start, end)):
            for a, b, role in by_thread.get(thread, ()):
                if a <= lo <= hi <= b:
                    labels[role].add(stream)
    if any(len(ids) != 1 or None in ids for ids in labels.values()):
        raise ValueError(
            "kernel launch correlation did not identify one stream per role"
        )
    solver, train = next(iter(labels[solver_range])), next(iter(labels[TRAIN]))
    if solver == train:
        raise ValueError("both roles mapped to the same stream")

    traces = defaultdict(list)
    contexts = set()
    sql = """SELECT start,end,deviceId,contextId,streamId
             FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=? AND end>? AND start<?"""
    for lo, hi, device, context, stream in db.execute(sql, (pid, start, end)):
        if lo < start or hi > end or lo >= hi or None in (device, context, stream):
            raise ValueError("incomplete kernel in measurement window")
        contexts.add((device, context))
        traces[stream].append((lo, hi))
    if len(contexts) != 1 or set(traces) != {solver, train}:
        raise ValueError(
            "expected exactly two active streams in one device and context"
        )
    device, context = next(iter(contexts))
    left = union_length(traces[solver])
    right = union_length(traces[train])
    union = union_length(traces[solver] + traces[train])
    overlap = left + right - union
    prefix = solver_range.removeprefix("FP64_").lower()
    return {
        "status": "measured",
        "window_ns": end - start,
        "device": device,
        "context": context,
        f"{prefix}_stream": solver,
        "training_stream": train,
        f"{prefix}_kernels": len(traces[solver]),
        "training_kernels": len(traces[train]),
        f"{prefix}_active_ns": left,
        "training_active_ns": right,
        "union_ns": union,
        "overlap_ns": overlap,
        "overlap_fraction_shorter": overlap / min(left, right),
    }


def inspect_trace(path, solver_range=FEM):
    if solver_range not in SCHEMAS:
        raise ValueError(f"unknown solver range: {solver_range}")
    report = {"schema": SCHEMAS[solver_range], "source": path.name}
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            report.update(_measure(db, solver_range))
    except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
        report.update(status="unverified", reason=str(exc))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--solver-range", choices=tuple(SCHEMAS), default=FEM)
    options = parser.parse_args()
    if options.trace.resolve() == options.out.resolve():
        parser.error("output would overwrite the source trace")
    result = inspect_trace(options.trace, options.solver_range)
    options.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))
    raise SystemExit(0 if result["status"] == "measured" else 2)
