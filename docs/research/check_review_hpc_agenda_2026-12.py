#!/usr/bin/env python3
"""Self-check for the RV-VISION-B1 review verdict file.

Checks (all must pass):
  1. review_hpc_agenda_2026-12.json parses as JSON
  2. reviewed points at docs/research/hpc_agenda_2026-12.json
  3. review item ids correspond 1:1 with agenda item ids
  4. every verdict is in {PASS, FIX, DUPLICATE, DROP}
  5. every item has non-empty evidence and reasons
  6. ledger_check.status and sibling_overlap.status are in
     {NOVEL, OVERLAP, PARTIAL, UNCHECKED} and are not UNCHECKED
  7. every FIX item carries a non-empty suggested_fix
  8. wave1.action is in {dev, add_case_spec, split, reuse, none}
  9. ledger_check.matches entries carry code/repo/phase
  10. the ledger output file review_hpc_agenda_2026-12.ledger.json parses
      and covers the same item ids

Usage: python3 docs/research/check_review_hpc_agenda_2026-12.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE / "review_hpc_agenda_2026-12.json"
AGENDA = HERE / "hpc_agenda_2026-12.json"
LEDGER = HERE / "review_hpc_agenda_2026-12.ledger.json"

VERDICTS = {"PASS", "FIX", "DUPLICATE", "DROP"}
STATUSES = {"NOVEL", "OVERLAP", "PARTIAL", "UNCHECKED"}
WAVE_ACTIONS = {"dev", "add_case_spec", "split", "reuse", "none"}


def main() -> int:
    errors: list[str] = []
    prints: list[str] = []

    try:
        review = json.load(open(REVIEW, encoding="utf-8"))
        prints.append(f"json_parse: OK ({REVIEW.name})")
    except Exception as exc:  # noqa: BLE001
        print(f"json_parse: FAIL ({exc})")
        return 1

    agenda = json.load(open(AGENDA, encoding="utf-8"))
    agenda_ids = [it["id"] for it in agenda["items"]]
    review_ids = [it.get("id") for it in review.get("items", [])]

    if review.get("reviewed") != "docs/research/hpc_agenda_2026-12.json":
        errors.append(f"reviewed field is {review.get('reviewed')!r}, expected the agenda path")
    else:
        prints.append("reviewed: OK (points at the agenda JSON)")

    if sorted(agenda_ids) == sorted(review_ids) and len(set(review_ids)) == len(review_ids):
        prints.append(f"ids_1to1: OK ({len(review_ids)}/{len(agenda_ids)})")
    else:
        missing = set(agenda_ids) - set(review_ids)
        extra = set(review_ids) - set(agenda_ids)
        errors.append(f"ids mismatch: missing={sorted(missing)} extra={sorted(extra)}")

    for it in review.get("items", []):
        iid = it.get("id", "?")
        if it.get("verdict") not in VERDICTS:
            errors.append(f"{iid}: verdict {it.get('verdict')!r} not in {sorted(VERDICTS)}")
        if not it.get("evidence"):
            errors.append(f"{iid}: evidence is empty")
        if not it.get("reasons"):
            errors.append(f"{iid}: reasons is empty")
        for field in ("ledger_check", "sibling_overlap"):
            st = (it.get(field) or {}).get("status")
            if st not in STATUSES:
                errors.append(f"{iid}: {field}.status {st!r} not in {sorted(STATUSES)}")
            elif st == "UNCHECKED":
                errors.append(f"{iid}: {field}.status is UNCHECKED")
        if it.get("verdict") == "FIX" and not (it.get("suggested_fix") or "").strip():
            errors.append(f"{iid}: FIX without suggested_fix")
        if (it.get("wave1") or {}).get("action") not in WAVE_ACTIONS:
            errors.append(f"{iid}: wave1.action {it.get('wave1')!r} not in {sorted(WAVE_ACTIONS)}")
        for m in (it.get("ledger_check") or {}).get("matches", []):
            if not all(k in m for k in ("code", "repo", "phase")):
                errors.append(f"{iid}: ledger match missing code/repo/phase: {m}")

    try:
        ledger = json.load(open(LEDGER, encoding="utf-8"))
        ledger_ids = [it.get("id") for it in ledger.get("items", [])]
        if sorted(ledger_ids) == sorted(agenda_ids):
            prints.append(f"ledger_output: OK ({len(ledger_ids)} items, snapshot entries={ledger.get('ledger_entries')})")
        else:
            errors.append(f"ledger output ids mismatch: {sorted(set(agenda_ids) ^ set(ledger_ids))}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ledger output unreadable: {exc}")

    for line in prints:
        print(line)
    for err in errors:
        print(f"ERROR: {err}")
    print(f"RESULT: {'FAIL' if errors else 'PASS'} ({len(errors)} error(s))")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
