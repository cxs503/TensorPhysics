#!/usr/bin/env python3
"""Ledger dedup for the 2026-12 HPC agenda review (RV-VISION-B1).

Read-only: loads the platform benchmark-case ledger snapshot of 2026-12-28
(789 entries; fields code/repo/title/physics/phase/anchor_slug/round/tol)
and the agenda JSON in this repo, then prints, per agenda item, the ledger
entries matched by repo + keyword scoring. Output is also written to
docs/research/review_hpc_agenda_2026-12.ledger.json.

Usage: python3 docs/research/review_hpc_agenda_2026-12.py [ledger_path]
"""
import json
import re
import sys
from pathlib import Path

AGENDA = Path(__file__).resolve().parent / "hpc_agenda_2026-12.json"
OUT = Path(__file__).resolve().parent / "review_hpc_agenda_2026-12.ledger.json"

# Per-item keyword sets (lowercase). First list = strong keywords (weight 3),
# second list = weak keywords (weight 1). Matching is on code+title+physics.
KEYWORDS = {
    "AG-01": (["gemm", "small_k", "small-k", "differentiable", "vjp", "autodiff"],
              ["matrix", "product", "contraction", "axis", "local_matrix"]),
    "AG-02": (["autodiff", "autograd", "gradient", "ad_", "ad-"],
              ["suboff", "shape", "drag", "stiffness", "differenti"]),
    "AG-03": (["bf16", "bfloat16", "mixed_precision", "mixed-precision", "vjp"],
              ["precision", "backward", "gate", "fp32", "fp64"]),
    "AG-04": (["amr", "adaptive", "refinement", "nested_shell", "nested-shell"],
              ["sphere", "re100", "re=100", "cd", "drag", "conservation"]),
    "AG-05": (["gpu", "throughput", "speedup", "kernel", "fused"],
              ["sparse", "assembly", "precondition", "stream", "overlap"]),
    "AG-06": (["numa", "utilization", "utilisation", "effective_efficiency", "cpu_node"],
              ["pinning", "affinity", "bandwidth", "idle", "queue"]),
    "AG-07": (["equivalence", "backend", "portability", "ladder", "l0", "l1", "l2"],
              ["accelerator", "bitwise", "rounding", "conservation", "golden"]),
    "AG-08": (["scaling", "mpi", "strong_scaling", "weak_scaling", "multinode", "multi-node"],
              ["domain_decomposition", "krylov", "poisson", "dof", "mlups"]),
    "AG-09": (["wall_model", "wall-model", "wallmodel", "les", "channel"],
              ["re_tau", "retau", "re180", "dns", "laminaris", "reynolds_stress"]),
    "AG-10": (["cross_arch", "cross-arch", "isa", "architecture", "sve", "neon", "avx"],
              ["ci", "workflow", "vectoris", "fallback", "compile"]),
    "AG-11": (["suboff", "resistance", "ittc", "friction", "ct_"],
              ["hull", "drag", "correlation", "fr02", "fr028", "fr0142"]),
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower())


def score(entry: dict, strong: list, weak: list) -> int:
    text = " ".join(norm(str(entry.get(k, ""))) for k in ("code", "title", "physics"))
    s = 0
    for kw in strong:
        if norm(kw) in text:
            s += 3
    for kw in weak:
        if norm(kw) in text:
            s += 1
    return s


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: review_hpc_agenda_2026-12.py <ledger_snapshot_json>", file=sys.stderr)
        return 2
    ledger_path = sys.argv[1]
    ledger = json.load(open(ledger_path, encoding="utf-8"))
    agenda = json.load(open(AGENDA, encoding="utf-8"))
    items = agenda["items"]
    result = {
        "ledger_snapshot": "the platform benchmark-case ledger snapshot of 2026-12-28",
        "ledger_entries": len(ledger),
        "agenda": str(AGENDA.name),
        "items": [],
    }
    for it in items:
        iid = it["id"]
        strong, weak = KEYWORDS.get(iid, ([], []))
        scored = []
        for e in ledger:
            s = score(e, strong, weak)
            if s > 0:
                scored.append((s, e))
        scored.sort(key=lambda p: (-p[0], p[1]["code"]))
        matches = [
            {
                "code": e["code"],
                "repo": e.get("repo"),
                "phase": e.get("phase"),
                "score": s,
                "title": (e.get("title") or "")[:120],
            }
            for s, e in scored[:8]
        ]
        result["items"].append(
            {"id": iid, "target_repo": it.get("target_repo"), "keywords": strong + weak,
             "n_matched": len(scored), "top_matches": matches}
        )
        print(f"== {iid} ({it.get('target_repo')}): {len(scored)} matched, top:")
        for m in matches[:5]:
            print(f"   [{m['score']:>2}] {m['code']} ({m['repo']}, {m['phase']}): {m['title'][:80]}")
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
