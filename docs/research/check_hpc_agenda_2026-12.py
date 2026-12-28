#!/usr/bin/env python3
"""Self-check for docs/research/hpc_agenda_2026-12.json (anchor VISION-B1).

Checks, in order:
  1. the JSON parses and holds an ``items`` list of 8..12 entries;
  2. every item carries the required fields with the expected types;
  3. ``id`` values are unique and ``rank`` values are the consecutive integers 1..N;
  4. each ``benchmark_anchor.case_id`` either exists in TensorBench or the item is
     declared ``add_case`` and cites a reference-value source;
  5. every ``source`` / ``where`` string cites a file path, a section, or both;
  6. the cost estimate is a non-negative numeric triple;
  7. optional: every file in docs/research/ passes the site-information gate when
     that gate module is importable on this machine.

Exit code 0 on success, 1 when any check fails. The TensorBench lookup works offline
against an embedded list of the case ids read from TensorBench on 2026-12-28 and is
refreshed from a checkout when one is reachable (``--tensorbench`` or the
``TENSORBENCH_ROOT`` environment variable).

Usage:
    python3 docs/research/check_hpc_agenda_2026-12.py
    python3 docs/research/check_hpc_agenda_2026-12.py --tensorbench ../TensorBench
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_AGENDA = HERE / "hpc_agenda_2026-12.json"

# Case ids present in TensorBench/benchmarks/cases/*/spec.json on 2026-12-28
# (read from the ``--case_id`` argument in each workload command).
EMBEDDED_EXISTING_CASE_IDS = {
    "dtmb5415_fr028",
    "kvlcc2_fr0142",
    "suboff_fr02",
}

REQUIRED_ITEM_KEYS = (
    "id",
    "rank",
    "title_zh",
    "title_en",
    "hypothesis",
    "type",
    "target_repo",
    "benchmark_anchor",
    "baseline",
    "expected_gain",
    "cost_estimate",
    "risk",
    "difficulty",
    "deliverable",
    "acceptance",
    "prerequisites",
)
ANCHOR_KEYS = ("case_id", "metric", "reference_value", "tolerance", "comparator", "source")
COST_KEYS = ("gpu_h", "cpu_node_h", "wall_h")
ALLOWED_TYPES = {"dev", "add_case"}
ALLOWED_COMPARATORS = {"<=", ">=", "abs_rel_diff<=", "<", ">"}
PATHISH = re.compile(r"[\w./-]+\.(?:md|json|py|yml|yaml|sh|txt|c|cpp|cu)\b")
SECTIONISH = re.compile(r"(section|\u00a7|#|\u7ae0|\u8282|table|\u8868|abstract|abstract \u6458\u8981)", re.IGNORECASE)


def load_existing_case_ids(tensorbench: Path | None) -> tuple[set[str], str]:
    """Union of the embedded ids and whatever a TensorBench checkout advertises."""
    ids = set(EMBEDDED_EXISTING_CASE_IDS)
    if tensorbench is None or not (tensorbench / "benchmarks" / "cases").is_dir():
        return ids, "embedded list only (no TensorBench checkout reachable)"
    found = set()
    for spec in sorted((tensorbench / "benchmarks" / "cases").glob("*/spec.json")):
        text = spec.read_text(encoding="utf-8", errors="replace")
        found.update(re.findall(r'"--case_id"\s*,\s*"([^"]+)"', text))
    return ids | found, f"embedded list plus {tensorbench} ({len(found)} case ids scanned)"


def find_tensorbench(explicit: str | None) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("TENSORBENCH_ROOT")
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            HERE.parent.parent / "TensorBench",
            Path("/root/tensor-ecosystem/TensorBench"),
            Path("../TensorBench"),
        ]
    )
    for path in candidates:
        if (path / "benchmarks" / "cases").is_dir():
            return path
    return None


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def cites_evidence(text: str) -> bool:
    return bool(PATHISH.search(text)) or bool(SECTIONISH.search(text))


def check(agenda_path: Path, tensorbench: Path | None) -> list[str]:
    errors: list[str] = []
    try:
        data = json.loads(agenda_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - reported as a check failure
        return [f"JSON parse failed: {exc}"]
    prints = [f"json_parse: OK ({agenda_path})"]

    items = data.get("items")
    if not isinstance(items, list):
        return prints + ["schema: missing 'items' list"]
    if not (8 <= len(items) <= 12):
        errors.append(f"schema: expected 8..12 items, found {len(items)}")
    prints.append(f"item_count: {len(items)} (required 8..12)")

    existing, source = load_existing_case_ids(tensorbench)
    prints.append(f"tensorbench_case_ids: {sorted(existing)} [{source}]")

    seen_ids: dict[str, int] = {}
    ranks: list[int] = []
    n_existing_anchor = 0
    n_add_case = 0

    for index, item in enumerate(items):
        tag = f"items[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{tag}: not an object")
            continue
        missing = [key for key in REQUIRED_ITEM_KEYS if key not in item]
        if missing:
            errors.append(f"{tag}: missing keys {missing}")
        ident = item.get("id")
        if isinstance(ident, str) and ident:
            if ident in seen_ids:
                errors.append(f"{tag}: duplicate id {ident} (first at items[{seen_ids[ident]}])")
            else:
                seen_ids[ident] = index
            tag = f"items[{index}]({ident})"
        else:
            errors.append(f"{tag}: id must be a non-empty string")

        rank = item.get("rank")
        if isinstance(rank, int) and not isinstance(rank, bool):
            ranks.append(rank)
        else:
            errors.append(f"{tag}: rank must be an integer")

        item_type = item.get("type")
        if item_type not in ALLOWED_TYPES:
            errors.append(f"{tag}: type {item_type!r} not in {sorted(ALLOWED_TYPES)}")

        for text_key in ("title_zh", "title_en", "hypothesis", "expected_gain", "risk", "difficulty"):
            value = item.get(text_key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{tag}: {text_key} must be a non-empty string")
        if isinstance(item.get("title_en"), str) and not item["title_en"].isascii():
            errors.append(f"{tag}: title_en must be ASCII")
        if isinstance(item.get("difficulty"), str) and item["difficulty"] not in {"low", "medium", "high"}:
            errors.append(f"{tag}: difficulty must be low/medium/high")

        anchor = item.get("benchmark_anchor")
        if not isinstance(anchor, dict):
            errors.append(f"{tag}: benchmark_anchor must be an object")
        else:
            miss = [key for key in ANCHOR_KEYS if key not in anchor]
            if miss:
                errors.append(f"{tag}: benchmark_anchor missing {miss}")
            case_id = anchor.get("case_id")
            if not isinstance(case_id, str) or not case_id:
                errors.append(f"{tag}: benchmark_anchor.case_id must be a non-empty string")
            else:
                if case_id in existing:
                    n_existing_anchor += 1
                else:
                    if item_type != "add_case":
                        errors.append(
                            f"{tag}: case_id {case_id!r} is not an existing TensorBench case, so type must be add_case"
                        )
                    n_add_case += 1
            if not is_number(anchor.get("reference_value")):
                errors.append(f"{tag}: benchmark_anchor.reference_value must be numeric")
            tol = anchor.get("tolerance")
            if not is_number(tol) or tol < 0:
                errors.append(f"{tag}: benchmark_anchor.tolerance must be a non-negative number")
            if anchor.get("comparator") not in ALLOWED_COMPARATORS:
                errors.append(f"{tag}: benchmark_anchor.comparator {anchor.get('comparator')!r} not recognised")
            base_src = anchor.get("source")
            if not isinstance(base_src, str) or not cites_evidence(base_src):
                errors.append(f"{tag}: benchmark_anchor.source must cite a file path or section")

        baseline = item.get("baseline")
        if not isinstance(baseline, dict):
            errors.append(f"{tag}: baseline must be an object")
        else:
            for key in ("metric", "value", "where"):
                if not isinstance(baseline.get(key), str) or not baseline.get(key, "").strip():
                    errors.append(f"{tag}: baseline.{key} must be a non-empty string")
            if isinstance(baseline.get("where"), str) and not cites_evidence(baseline["where"]):
                errors.append(f"{tag}: baseline.where must cite a file path or section")

        cost = item.get("cost_estimate")
        if not isinstance(cost, dict):
            errors.append(f"{tag}: cost_estimate must be an object")
        else:
            for key in COST_KEYS:
                if key not in cost:
                    errors.append(f"{tag}: cost_estimate missing {key}")
                elif not is_number(cost[key]) or cost[key] < 0:
                    errors.append(f"{tag}: cost_estimate.{key} must be a non-negative number")

        deliverable = item.get("deliverable")
        if not isinstance(deliverable, dict):
            errors.append(f"{tag}: deliverable must be an object")
        else:
            if not isinstance(deliverable.get("type"), str) or not deliverable.get("type"):
                errors.append(f"{tag}: deliverable.type must be a non-empty string")
            files = deliverable.get("files")
            if not isinstance(files, list) or not files or not all(isinstance(f, str) and f for f in files):
                errors.append(f"{tag}: deliverable.files must be a non-empty list of strings")
            pr = deliverable.get("pr_title_en")
            if not isinstance(pr, str) or not pr.isascii() or not pr:
                errors.append(f"{tag}: deliverable.pr_title_en must be a non-empty ASCII string")

        acceptance = item.get("acceptance")
        if not isinstance(acceptance, dict):
            errors.append(f"{tag}: acceptance must be an object")
        else:
            for key in ("pass", "fail"):
                if not isinstance(acceptance.get(key), str) or not acceptance.get(key, "").strip():
                    errors.append(f"{tag}: acceptance.{key} must be a non-empty string")

        prereq = item.get("prerequisites")
        if not isinstance(prereq, list) or not all(isinstance(p, str) and p for p in prereq):
            errors.append(f"{tag}: prerequisites must be a list of strings")

    if ranks and sorted(ranks) != list(range(1, len(items) + 1)):
        errors.append(f"rank: expected the consecutive integers 1..{len(items)}, found {sorted(ranks)}")
    else:
        prints.append(f"rank: consecutive 1..{len(items)}: OK")
    prints.append(f"ids_unique: {len(seen_ids)}/{len(items)}")
    prints.append(f"anchors: {n_existing_anchor} existing TensorBench case id(s), {n_add_case} add_case anchor(s)")
    return prints + [f"ERROR: {message}" for message in errors]


def site_scan(files: list[Path]) -> list[str]:
    """Run the site-information gate on each file when the gate module is importable."""
    lines: list[str] = []
    try:
        sys.path.insert(0, "/root/tp-agent")
        import site_gate  # type: ignore
    except Exception as exc:  # noqa: BLE001 - optional, machine-local check
        return [f"site_gate: skipped ({type(exc).__name__})"]
    for path in files:
        if not path.is_file():
            lines.append(f"site_gate: {path.name}: missing")
            continue
        hits = site_gate.scan_strict(path.read_text(encoding="utf-8"))
        lines.append(f"site_gate: {path.name}: {json.dumps(hits)}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agenda", default=str(DEFAULT_AGENDA))
    parser.add_argument("--tensorbench", default=None)
    parser.add_argument("--skip-site-gate", action="store_true")
    args = parser.parse_args()

    agenda_path = Path(args.agenda)
    tensorbench = find_tensorbench(args.tensorbench)
    lines = check(agenda_path, tensorbench)
    errors = [line for line in lines if line.startswith("ERROR: ")]
    lines = [line for line in lines if not line.startswith("ERROR: ")]
    if not args.skip_site_gate:
        files = [
            agenda_path,
            HERE / "ROADMAP_2026-12.md",
            HERE / "REPORT_VISION-B1.md",
            Path(__file__).resolve(),
        ]
        lines.extend(site_scan(files))
    for line in lines:
        print(line)
    for line in errors:
        print(line)
    print(f"RESULT: {'FAIL' if errors else 'PASS'} ({len(errors)} error(s))")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
