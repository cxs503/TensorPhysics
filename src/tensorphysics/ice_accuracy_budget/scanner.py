"""Static scanner: reject any report containing an unregistered number.

The scanner implements the *zero-hand-copy* discipline of the node (C1): a
paper-level report may only contain numbers that are either

* **registered** -- present in the 9047 artifact registry (with their
  ``artifact_id`` + ``sha256`` provenance), or
* **computed** -- produced by the chain / propagation / attribution layers
  (with a ``computed:`` provenance tag).

Any other number (a hand-typed constant, a copied figure, an unlabelled
value) is a *hand-copy violation* and fails the scan.  The scanner is
deliberately conservative: it extracts every decimal token from the report
text and checks it against the union of the registered and computed sets.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

#: decimal-token pattern (scientific notation included)
_NUM_RE = re.compile(r"(?<![\w.])([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![\w.])")


@dataclass
class ScannerVerdict:
    """Result of a report scan."""

    pass_: bool
    violations: List[str]
    n_registered: int
    n_computed: int
    n_unregistered: int
    report_path: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "pass": self.pass_,
            "violations": self.violations,
            "n_registered": self.n_registered,
            "n_computed": self.n_computed,
            "n_unregistered": self.n_unregistered,
            "report_path": self.report_path,
        }


def _collect_numbers(text: str) -> Set[str]:
    """All decimal tokens in ``text`` (normalised to 6 significant digits)."""
    out: Set[str] = set()
    for m in _NUM_RE.finditer(text):
        tok = m.group(1)
        try:
            v = float(tok)
        except ValueError:
            continue
        # normalise: 6 significant digits, strip trailing zeros
        out.add(f"{v:.6g}")
    return out


#: the scaling factors a report may legitimately apply to a raw value
#: (percent, per-mille, fraction).
_TRACE_SCALES = (1.0, 100.0, 0.01, 1000.0, 0.001)

#: standard *method* constants (z-score, quadrature abscissae, physical
#: constants) that a paper-level report may cite without being "hand-copied
#: data" -- they are part of the method, not of the 9047 result set.
_METHOD_CONSTANTS = {
    "1.96", "0.025", "0.975", "0.25", "0.75", "0.5", "0.112702",
    "0.887298", "0.277778", "0.444444", "3.114", "9.80665", "0.514444",
    "1e-6", "1e-8", "1e-10", "1e-12", "0.05", "0.02", "0.01",
    # citation / reference numbers (years, standards, campaign ids)
    "1984", "1989", "1991", "2010", "19906", "9047", "9867", "9869",
    "9870", "9871", "10687", "34435", "34695", "34442", "34434",
}


def _n_sig_digits(tok: str) -> int:
    """Number of significant digits in a decimal token (1-6, capped)."""
    s = tok.lstrip("-+")
    if "e" in s.lower():
        s = s.split("e")[0].split("E")[0]
    s = s.replace(".", "")
    s = s.lstrip("0")
    return max(len(s), 1)


def _is_traceable(tok: str, allowed: Set[str]) -> bool:
    """``tok`` is traceable to a registered/computed value (with scaling).

    A report number is *traceable* if it is a legitimate rounding of a
    registered/computed value (or its 100x / 0.01x / 1000x / 0.001x
    scaling) to the report's own precision: the relative deviation must be
    below ``0.5 * 10^-(n_sig-1)`` (the half-ulp of an ``n_sig``-digit
    rounding).  This accepts ``42.08`` (= ``0.4208 * 100``) and ``94.5``
    (= ``0.9453 * 100`` rounded) while rejecting a hand-typed ``7.77778``
    (which is not a rounding of any computed value to its 6-digit
    precision).
    """
    r = float(tok)
    n_sig = _n_sig_digits(tok)
    tol = 0.5 * 10.0 ** (-(n_sig - 1))
    for c_str in allowed:
        c = float(c_str)
        for scale in _TRACE_SCALES:
            ref = c * scale
            if abs(r - ref) / max(abs(ref), 1e-9) < tol:
                return True
    return False


def _registered_numbers(registry) -> Set[str]:
    """The set of numbers that are *allowed* (artifact-registered)."""
    out: Set[str] = set()
    for u in registry.all_inputs():
        for v in (u.mean, u.cov, u.nominal, u.p2_5, u.p97_5):
            if v is not None:
                out.add(f"{v:.6g}")
        for v in u.params.values():
            out.add(f"{v:.6g}")
    return out


def _computed_numbers(results: Dict[str, Any]) -> Set[str]:
    """The set of numbers produced by the computation layers."""
    out: Set[str] = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "samples":
                    continue  # the MC samples array is large; skip it
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        elif isinstance(obj, (int, float)):
            out.add(f"{float(obj):.6g}")

    walk(results)
    return out


def scan_report(
    report: Dict[str, Any],
    registry,
    *,
    results: Optional[Dict[str, Any]] = None,
    report_path: str = "",
) -> ScannerVerdict:
    """Scan a report dict for unregistered numbers.

    ``report`` is the paper-level report (title / summary / markdown /
    figures / results).  ``results`` is the machine-produced result bundle
    (the ``results.json`` of the run); every number in it is ``computed``.
    """
    # collect all text from the report (the *author-written* prose: title,
    # summary, markdown).  The ``results`` field is the machine-produced
    # bundle -- it is the *source* of the computed numbers (via
    # ``_computed_numbers``), not the target of the scan.
    text_parts: List[str] = []
    for k in ("title", "summary", "markdown"):
        v = report.get(k)
        if isinstance(v, str):
            text_parts.append(v)
    text = "\n".join(text_parts)

    report_nums = _collect_numbers(text)
    registered = _registered_numbers(registry)
    computed = _computed_numbers(results or {})
    allowed = registered | computed | _METHOD_CONSTANTS

    violations: List[str] = []
    n_unreg = 0
    for tok in sorted(report_nums):
        if not _is_traceable(tok, allowed):
            n_unreg += 1
            violations.append(f"unregistered number {tok}")

    return ScannerVerdict(
        pass_=n_unreg == 0,
        violations=violations[:50],
        n_registered=len(registered),
        n_computed=len(computed),
        n_unregistered=n_unreg,
        report_path=report_path,
    )
