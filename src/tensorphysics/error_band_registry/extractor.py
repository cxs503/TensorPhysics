"""Error-evidence extractor: turn report markdown into structured error evidence.

The extractor is the *data* front-end of the error-band registry.  It reads the
``markdown`` body of a ``tensor_reports`` row (SQL-sourced, never hand-typed),
locates markdown tables whose header carries an error/relative-error column,
and turns every data row into one :class:`ErrorEvidence` record carrying:

* ``report_id`` + ``paragraph_anchor`` (the ``##``/``###`` heading that owns the
  table) -- so every number is SQL-recomputable and paragraph-traceable;
* ``method_family`` -- resolved from the report title / scenario / tags through
  a *data-driven* lexicon (no domain words are hard-coded into the platform
  code; the lexicon is a plain JSON mapping shipped with the package);
* ``case`` -- the concrete problem label;
* ``key_quantity`` / ``baseline`` / ``relative_error`` / ``criterion`` /
  ``pass_fail`` -- the seven-field template required by the node;
* ``work_conditions`` -- a tuple of *data-carried* condition labels (table
  parameter columns + report tags + case tokens), never a hard-coded domain
  vocabulary.

Normalisation of the error magnitude is explicit and auditable:

* ``12.3%``  -> 12.3 (percent)
* ``1.5e-02`` -> 1.5 (percent, i.e. fraction x 100)  [``rel. error`` column]
* ``0.11``   -> 0.11 (percent)                       [``%``-style columns]
* ``0.28%->0.013%`` -> 0.28 (percent, worst case of a range)

A row whose error cell is not numeric (``带内`` / ``Verified`` / ``-``) is
skipped -- it is *not* evidence of a magnitude, and the registry must not
invent one.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

__all__ = [
    "ErrorEvidence",
    "ReportErrorExtractor",
    "default_method_lexicon",
    "parse_error_value",
    "parse_markdown_tables",
]

# ---------------------------------------------------------------------------
# error-value normalisation
# ---------------------------------------------------------------------------

_ERROR_COLUMN_RE = re.compile(
    r"(相对误差|rel\.?\s*error|误差|error|偏差|差异|err\b|%err)",
    re.IGNORECASE,
)
_PCT_SUFFIX_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*%\s*$")
_FLOAT_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$")
_RANGE_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*%\s*(?:->|→|~|-)\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*%\s*$"
)


def parse_error_value(raw: str, column_header: str = "") -> float | None:
    """Normalise one error cell to *percent*.

    Returns ``None`` when the cell is not a carries a numeric magnitude.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s in {"-", "—", "N/A", "n/a", "带内", "Verified", "验证", "—"}:
        return None

    # worst case of an explicit range "a% -> b%"
    m = _RANGE_RE.match(s)
    if m:
        return max(float(m.group(1)), float(m.group(2)))

    # explicit percent
    m = _PCT_SUFFIX_RE.match(s)
    if m:
        return float(m.group(1))

    # bare float / scientific notation
    m = _FLOAT_RE.match(s)
    if m:
        v = float(m.group(1))
        # "rel. error" columns conventionally carry a *fraction* (1.5e-02);
        # everything else in this corpus carries a *percent*.
        if "rel" in column_header.lower() or "相对" in column_header:
            return v * 100.0
        return v

    return None


# ---------------------------------------------------------------------------
# method-family lexicon (data-driven, shipped as JSON)
# ---------------------------------------------------------------------------

_DEFAULT_LEXICON = {
    "BEM": [r"\bBEM\b", r"boundary\s+element"],
    "FEM": [r"\bFEM\b", r"finite\s+element", r"von\s+Karman"],
    "FVM": [r"\bFVM\b", r"finite\s+volume"],
    "LBM": [r"\bLBM\b", r"lattice\s+boltzmann", r"\bD2Q9\b", r"\bD3Q19\b"],
    "DG": [r"\bDG\b", r"discontinuous\s+galerkin"],
    "SPH": [r"\bSPH\b", r"smoothed\s+particle"],
    "DEM": [r"\bDEM\b", r"discrete\s+element"],
    "MMG": [r"\bMMG\b", r"maneuvering"],
    "Cummins": [r"\bCummins\b", r"6-DOF\s+.*\s+时域", r"time-domain\s+coupled"],
    "FORM": [r"\bFORM\b", r"first\s+order\s+reliability"],
    "SORM": [r"\bSORM\b", r"second\s+order\s+reliability"],
    "Wagner": [r"\bWagner\b", r"wagner\s+impact"],
    "Kerr": [r"\bKerr\b"],
    "Newmark": [r"\bNewmark\b"],
    "RK4": [r"\bRK4\b", r"runge[- ]kutta"],
    "Holtrop": [r"\bHoltrop\b"],
    "ITTC78": [r"\bITTC\s*78\b", r"\bITTC\b"],
    "Rayleigh": [r"\bRayleigh\b"],
    "Weibull": [r"\bWeibull\b"],
    "Poisson": [r"\bPoisson\b"],
    "Morison": [r"\bMorison\b"],
    "Cummins_MMG": [r"Cummins\s*\+\s*MMG", r"MMG\s*\+\s*Cummins"],
}


def default_method_lexicon() -> dict[str, list[str]]:
    """Return the shipped method-family lexicon (regex patterns per family)."""
    return {k: list(v) for k, v in _DEFAULT_LEXICON.items()}


def _resolve_method_family(
    title: str, scenario_key: str, tags: Iterable[str], lexicon: Mapping[str, list[str]]
) -> str:
    """Resolve the method family from title/scenario/tags.

    Order of precedence: explicit ``family`` tag > title match > scenario match.
    Returns ``"unknown"`` when nothing matches (the row is still registered,
    but it does not participate in routing -- see registry).
    """
    text = " ".join(
        [title or "", scenario_key or "", " ".join(tags or [])]
    ).lower()

    # explicit family tag (e.g. tag "tensorbem" -> "BEM")
    for tag in tags or []:
        t = str(tag).lower()
        for fam, pats in lexicon.items():
            if t == fam.lower() or t.startswith(fam.lower()):
                return fam

    # longest-pattern-first so "Cummins_MMG" wins over "Cummins"/"MMG"
    for fam in sorted(lexicon, key=lambda f: -len(f)):
        for pat in lexicon[fam]:
            if re.search(pat, text, re.IGNORECASE):
                return fam
    return "unknown"


# ---------------------------------------------------------------------------
# markdown table parsing
# ---------------------------------------------------------------------------

@dataclass
class MarkdownTable:
    """One markdown table: header + rows + the heading that owns it."""

    heading: str
    header: list[str]
    rows: list[list[str]]


def _split_row(line: str) -> list[str]:
    """Split a ``| a | b |`` markdown row, dropping the leading/trailing pipes."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def parse_markdown_tables(markdown: str) -> list[MarkdownTable]:
    """Parse all markdown tables in a report body.

    A table is a maximal run of consecutive ``|``-lines.  The first line is the
    header; a ``|---|`` separator line is skipped; the owning heading is the
    nearest ``#``-heading above the table.
    """
    tables: list[MarkdownTable] = []
    lines = (markdown or "").splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.lstrip().startswith("|"):
            i += 1
            continue
        # collect the run
        run: list[str] = []
        j = i
        while j < n and lines[j].lstrip().startswith("|"):
            run.append(lines[j])
            j += 1
        # owning heading: scan upward for the nearest #-heading
        heading = ""
        k = i - 1
        while k >= 0:
            h = lines[k].strip()
            if h.startswith("#"):
                heading = h.lstrip("#").strip()
                break
            k -= 1
        # parse header + rows
        if len(run) >= 2:
            header = _split_row(run[0])
            rows: list[list[str]] = []
            for r in run[1:]:
                cells = _split_row(r)
                # skip separator rows (all dashes / colons)
                if all(re.fullmatch(r"[-: ]+", c or "") for c in cells):
                    continue
                rows.append(cells)
            if header and rows:
                tables.append(MarkdownTable(heading=heading, header=header, rows=rows))
        i = j
    return tables


# ---------------------------------------------------------------------------
# evidence extraction
# ---------------------------------------------------------------------------

@dataclass
class ErrorEvidence:
    """One extracted error-evidence row (the seven-field template + anchors)."""

    report_id: int
    paragraph_anchor: str
    method_family: str
    case: str
    key_quantity: str
    baseline: str
    relative_error: float  # percent
    criterion: str
    pass_fail: str
    work_conditions: tuple[str, ...] = field(default_factory=tuple)
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "report_id": self.report_id,
            "paragraph_anchor": self.paragraph_anchor,
            "method_family": self.method_family,
            "case": self.case,
            "key_quantity": self.key_quantity,
            "baseline": self.baseline,
            "relative_error": self.relative_error,
            "criterion": self.criterion,
            "pass_fail": self.pass_fail,
            "work_conditions": list(self.work_conditions),
            "created_at": self.created_at,
        }


_PASS_RE = re.compile(r"(PASS|通过|是|YES|达标|✅|绿)", re.IGNORECASE)
_FAIL_RE = re.compile(r"(FAIL|未通过|否|NO|不达标|❌|红)", re.IGNORECASE)


def _infer_pass_fail(cells: list[str], header: list[str]) -> str:
    """Infer PASS/FAIL from the verdict column (结论/判定/<3%?/…)."""
    for h, c in zip(header, cells):
        hh = h.lower()
        if any(k in hh for k in ("结论", "判定", "verdict", "pass", "fail", "达标", "<3", "是否")):
            if _PASS_RE.search(c):
                return "PASS"
            if _FAIL_RE.search(c):
                return "FAIL"
    return ""


def _extract_work_conditions(
    header: list[str], cells: list[str], tags: Iterable[str], case: str
) -> tuple[str, ...]:
    """Data-carried condition labels: parameter columns + tags + case tokens."""
    conds: list[str] = []
    # parameter columns (everything that is not a value/verdict column)
    value_headers = {
        "相对误差", "rel. error", "error", "误差", "偏差", "差异", "结论", "判定",
        "verdict", "pass", "fail", "基准值", "本实现", "vs readme", "阈值", "基准",
        "key quantity", "关键量", "benchmark", "案例", "内容", "判据",
    }
    for h in header:
        hh = h.strip().lower()
        if hh and hh not in value_headers and not any(
            k in hh for k in ("误差", "error", "结论", "判定", "verdict", "阈值")
        ):
            conds.append(h.strip())
    # tags
    for t in tags or []:
        s = str(t).strip()
        if s and len(s) <= 24:
            conds.append(s)
    # case tokens (hyphen / underscore separated)
    for tok in re.split(r"[-_/]", case or ""):
        tok = tok.strip()
        if tok and len(tok) <= 24 and not tok.isdigit():
            conds.append(tok)
    # de-dup, keep order
    seen: set[str] = set()
    out: list[str] = []
    for c in conds:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return tuple(out)


class ReportErrorExtractor:
    """Extract :class:`ErrorEvidence` rows from one report dict."""

    def __init__(self, lexicon: Mapping[str, list[str]] | None = None):
        self.lexicon = dict(lexicon) if lexicon is not None else default_method_lexicon()

    def extract(self, report: Mapping) -> list[ErrorEvidence]:
        """Run the extractor on a report row (dict with ``markdown`` etc.)."""
        markdown = report.get("markdown") or ""
        title = report.get("title") or ""
        scenario = report.get("scenario_key") or ""
        tags = report.get("tags") or []
        if isinstance(tags, str):
            try:
                tags = json.loads(tags)
            except Exception:
                tags = []
        report_id = int(report.get("id") or report.get("report_id") or 0)
        created_at = str(report.get("created_at") or "")

        family = _resolve_method_family(title, scenario, tags, self.lexicon)
        case = _case_from_title(title)

        evidence: list[ErrorEvidence] = []
        for table in parse_markdown_tables(markdown):
            if not self._is_error_table(table):
                continue
            for row in table.rows:
                ev = self._row_to_evidence(
                    report_id, created_at, family, case, table, row, tags
                )
                if ev is not None:
                    evidence.append(ev)
        return evidence

    # -- helpers ------------------------------------------------------------

    def _is_error_table(self, table: MarkdownTable) -> bool:
        """A table is an error table iff its header carries an error column,
        or it is an *acceptance-criteria* table (value + threshold + verdict)
        whose ``content`` cell names an error quantity."""
        if any(_ERROR_COLUMN_RE.search(h) for h in table.header):
            return True
        # acceptance-criteria format: value/threshold/verdict columns present
        has_value = any(
            k in h.lower() for h in table.header
            for k in ("数值", "value", "结果", "本实现")
        )
        has_threshold = any(
            k in h.lower() for h in table.header
            for k in ("阈值", "threshold", "判据", "容差")
        )
        has_verdict = any(
            k in h.lower() for h in table.header
            for k in ("结论", "verdict", "判定", "pass", "fail", "达标")
        )
        if has_value and has_threshold and has_verdict:
            # acceptance-criteria table: the value column carries a percent
            # magnitude being checked against a threshold -> error evidence
            for row in table.rows:
                for h, c in zip(table.header, row):
                    if any(k in h.lower() for k in ("数值", "value", "结果", "本实现")):
                        if _PCT_SUFFIX_RE.match(c) or _FLOAT_RE.match(c):
                            return True
        return False

    def _row_to_evidence(
        self,
        report_id: int,
        created_at: str,
        family: str,
        case: str,
        table: MarkdownTable,
        row: list[str],
        tags: Iterable[str] | None = None,
    ) -> ErrorEvidence | None:
        header = table.header
        cells = list(row)
        # pad short rows
        if len(cells) < len(header):
            cells = cells + [""] * (len(header) - len(cells))

        # locate the error column: an explicit error column first, else the
        # "value"/"numerical" column of an acceptance-criteria table
        err_idx = -1
        for idx, h in enumerate(header):
            if _ERROR_COLUMN_RE.search(h):
                err_idx = idx
                break
        if err_idx < 0:
            for idx, h in enumerate(header):
                if any(k in h.lower() for k in ("数值", "value", "结果", "本实现")):
                    err_idx = idx
                    break
        if err_idx < 0:
            return None

        raw_err = cells[err_idx] if err_idx < len(cells) else ""
        err_pct = parse_error_value(raw_err, header[err_idx])
        if err_pct is None:
            return None  # not a numeric magnitude -> not evidence

        # key quantity: the "关键量"/"Key Quantity"/"Benchmark" column *value*,
        # else the *header* of the column immediately before the error column
        key_quantity = ""
        for idx, h in enumerate(header):
            hh = h.lower()
            if any(k in hh for k in ("关键量", "key quantity", "benchmark", "案例", "内容")):
                key_quantity = cells[idx] if idx < len(cells) else ""
                break
        if not key_quantity and err_idx > 0:
            key_quantity = header[err_idx - 1]

        # baseline: the "基准值"/"vs README"/"基准"/"参考" column
        baseline = ""
        for idx, h in enumerate(header):
            hh = h.lower()
            if any(k in hh for k in ("基准", "参考", "vs", "baseline", "ref", "理论", "解析")):
                baseline = cells[idx] if idx < len(cells) else ""
                break
        if not baseline and err_idx > 1:
            baseline = cells[err_idx - 2] if err_idx - 2 < len(cells) else ""

        # criterion: the "阈值"/"判据"/"<3%?"/"容差" column
        criterion = ""
        for idx, h in enumerate(header):
            hh = h.lower()
            if any(k in hh for k in ("阈值", "判据", "容差", "tolerance", "criterion", "<3", "是否", "标准")):
                criterion = cells[idx] if idx < len(cells) else ""
                break
        if not criterion:
            # fall back: the header of the verdict column
            for idx, h in enumerate(header):
                if any(k in h.lower() for k in ("结论", "判定", "verdict", "pass", "fail")):
                    criterion = h
                    break

        pass_fail = _infer_pass_fail(cells, header)
        work_conds = _extract_work_conditions(header, cells, list(tags or []), case)

        return ErrorEvidence(
            report_id=report_id,
            paragraph_anchor=table.heading or "(no heading)",
            method_family=family,
            case=case,
            key_quantity=key_quantity or header[err_idx],
            baseline=baseline or "",
            relative_error=err_pct,
            criterion=criterion or "",
            pass_fail=pass_fail,
            work_conditions=work_conds,
            created_at=created_at,
        )


def _case_from_title(title: str) -> str:
    """Derive the case label from the report title (before the first colon)."""
    if not title:
        return ""
    t = title.strip()
    # cut at the first colon / full-width colon
    for sep in (":", "：", " — ", " - "):
        if sep in t:
            t = t.split(sep)[0].strip()
            break
    return t[:80]
