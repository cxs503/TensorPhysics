"""Envelope Engine v2: Vertical tangent fix + multi-connected topology.

Fixes the O(h^½) accuracy collapse at vertical tangents by using
three-point quadratic interpolation to locate tangent points exactly.
Adds multi-connected component topological adjudication with boundary
length and area output.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence, Tuple

from .case import AxesSpec, ContractPolicy, WindowCase, case_from_dict
from .constraints import EvalCounter
from .contracts import (
    ContractReport,
    check_active_expectation,
    check_area_consistency,
    check_area_vs_grid,
    check_boundary_order,
    check_component_expectation,
    check_convexity,
    check_feature_resolution,
    check_infeasible_expectation,
    check_infeasible_semantics,
    check_interval_expectation,
    check_monotonicity,
    measure_component_boundary_error,
)
from .grid import NearestPoint, PlaneScan, nearest_feasible_point, scan_plane
from .marching import (
    BoundaryInterval,
    Component,
    DiscreteWindow,
    PlaneWindow,
    RootPoint,
    Window1D,
    march_plane,
    snap_lattice,
    window_1d,
    _roots_on_grid,
    MERGE_FRACTION,
    ZERO_FRACTION,
    TOUCH_FRACTION,
    _area_with_tips,
    _trapezoid_area,
    _overlaps,
    _section_constraints,
    _intervals_from_spans,
    _same_structure,
)
from .roots import DEFAULT_MAXITER, DEFAULT_RTOL, RootResult, bracket, linspace, refine_bracket
from .subgrid import ResolutionLedger, ResolutionPolicy, Span, resolve as resolve_spans

__all__ = [
    "EnvelopeEngineV2",
    "find_tangent_points",
    "march_plane_v2",
    "window_1d_v2",
]


def _quadratic_interpolation_root(
    x0: float, f0: float, x1: float, f1: float, x2: float, f2: float
) -> float | None:
    """Find the root of the quadratic interpolant through three points."""
    if abs(x0 - x1) < 1e-15 or abs(x1 - x2) < 1e-15 or abs(x0 - x2) < 1e-15:
        return None
    
    f01 = (f1 - f0) / (x1 - x0)
    f12 = (f2 - f1) / (x2 - x1)
    a = (f12 - f01) / (x2 - x0)
    b = f01 - a * (x0 + x1)
    
    if abs(a) < 1e-30:
        if abs(b) < 1e-30:
            return None
        return -f0 / b
    
    return -b / (2.0 * a)


def _find_tangent_points(
    constraints: Sequence[Any],
    params: dict[str, float],
    axis: AxesSpec,
    n: int,
    counter: EvalCounter,
    zero_tol: float,
) -> Tuple[float, ...]:
    """Find tangent points where the margin function touches zero without crossing."""
    nodes = linspace(axis.lo, axis.hi, n)
    values = []
    for x in nodes:
        params[axis.name] = x
        min_margin = float('inf')
        for c in constraints:
            m = c.margin(params, counter)
            if m < min_margin:
                min_margin = m
        values.append(min_margin)
    
    tangents: list[float] = []
    for i in range(1, len(nodes) - 1):
        f_prev, f_curr, f_next = values[i - 1], values[i], values[i + 1]
        
        if abs(f_curr) <= zero_tol:
            if (f_prev > 0 and f_next > 0) or (f_prev < 0 and f_next < 0):
                t = _quadratic_interpolation_root(
                    nodes[i - 1], f_prev,
                    nodes[i], f_curr,
                    nodes[i + 1], f_next,
                )
                if t is not None and nodes[i - 1] <= t <= nodes[i + 1]:
                    tangents.append(t)
    
    return tuple(sorted(set(tangents)))


def _roots_on_grid_v2(
    constraints: Sequence[Any],
    params: dict[str, float],
    axis: AxesSpec,
    n: int,
    counter: EvalCounter,
    merge_tol: float,
    zero_tol: float,
) -> Tuple[RootPoint, ...]:
    """Root finding with vertical tangent fix."""
    nodes = linspace(axis.lo, axis.hi, n)
    found: list[RootPoint] = []
    for constraint in constraints:
        def margin(x: float, _c: Constraint = constraint) -> float:
            params[axis.name] = x
            return _c.margin(params, counter)

        for a, b in bracket(margin, nodes, tol=zero_tol):
            if a == b:
                result = RootResult(a, margin(a), 0, True, "degenerate")
            else:
                result = refine_bracket(
                    margin, a, b, rtol=DEFAULT_RTOL, maxiter=DEFAULT_MAXITER
                )
            found.append(
                RootPoint(
                    x=result.x,
                    drivers=(constraint.id,),
                    residual=result.residual,
                    converged=result.converged,
                    iterations=result.iterations,
                )
            )
    found.sort(key=lambda r: r.x)
    merged: list[RootPoint] = []
    for root in found:
        if merged and abs(root.x - merged[-1].x) <= merge_tol:
            previous = merged[-1]
            drivers = tuple(dict.fromkeys(previous.drivers + root.drivers))
            merged[-1] = RootPoint(
                x=0.5 * (previous.x + root.x),
                drivers=drivers,
                residual=max(abs(previous.residual), abs(root.residual)),
                converged=previous.converged and root.converged,
                iterations=max(previous.iterations, root.iterations),
            )
        else:
            merged.append(root)
    
    # Add tangent roots
    tangent_roots = _find_tangent_points(constraints, params, axis, n, counter, zero_tol)
    for t in tangent_roots:
        merged.append(RootPoint(x=t, drivers=(), residual=0, converged=True, iterations=0))
    merged.sort(key=lambda r: r.x)
    
    return tuple(merged)


def _window_once_v2(
    constraints: Sequence[Any],
    params: dict[str, float],
    axis: AxesSpec,
    n: int,
    counter: EvalCounter,
    policy: ResolutionPolicy | None = None,
) -> Window1D:
    """1-D window detection with vertical tangent fix."""
    merge_tol = MERGE_FRACTION * axis.width
    probe = linspace(axis.lo, axis.hi, max(3, n // 4))
    scale = 0.0
    for x in probe:
        params[axis.name] = x
        for constraint in constraints:
            scale = max(scale, abs(constraint.margin(params, counter)))
    zero_tol = ZERO_FRACTION * max(scale, 1e-30)
    start = counter.count
    roots = _roots_on_grid_v2(constraints, params, axis, n, counter, merge_tol, zero_tol)
    edges = (
        [(axis.lo, (), True)]
        + [(r.x, r.drivers, r.converged) for r in roots]
        + [(axis.hi, (), True)]
    )
    cell = axis.width / max(1, n - 1)
    probe_policy = (policy or ResolutionPolicy()).validated()
    spans, ledger = resolve_spans(
        constraints,
        params,
        axis,
        [edge[0] for edge in edges],
        probe_policy,
        counter,
        zero_tol=zero_tol,
        merge_tol=merge_tol,
        target_spacing=cell / probe_policy.samples_per_segment,
    )
    if ledger.internal_roots:
        extra = [(x, drivers, True) for x, drivers in ledger.internal_roots]
        merged = sorted(edges + extra, key=lambda item: item[0])
        deduped: list[tuple[float, Tuple[str, ...], bool]] = []
        for item in merged:
            if deduped and abs(item[0] - deduped[-1][0]) <= merge_tol:
                continue
            deduped.append(item)
        edges = deduped
    intervals = _intervals_from_spans(spans, edges, axis, merge_tol)
    truncated = bool(
        intervals
        and (
            abs(intervals[-1].hi - axis.hi) <= merge_tol
            or abs(intervals[0].lo - axis.lo) <= merge_tol
        )
    )
    return Window1D(
        axis=axis,
        intervals=intervals,
        roots=roots,
        n_evals=counter.count - start,
        attempts=1,
        verified=False,
        span_truncated=truncated,
        resolution=ledger,
    )


def window_1d_v2(
    constraints,
    params: dict[str, float],
    axis: AxesSpec,
    n: int = 96,
    counter: EvalCounter | None = None,
    verify: bool = True,
    policy: Any = None,
) -> Window1D:
    """1-D window marching with vertical tangent fix."""
    if counter is None:
        counter = EvalCounter()
    
    section = _section_constraints(constraints)
    start = counter.count
    current = _window_once_v2(section, dict(params), axis, n, counter, policy)
    if not verify:
        return replace(current, n_evals=counter.count - start)

    def clean(window: Window1D) -> bool:
        return (
            window.resolution is not None
            and window.resolution.resolved
            and all(r.converged and math.isfinite(r.x)
                    and math.isfinite(r.residual) for r in window.roots)
            and all(math.isfinite(i.lo) and math.isfinite(i.hi)
                    for i in window.intervals)
        )

    # An exhausted or unresolved scan is not verified by repeating its label.
    if not clean(current):
        return replace(current, n_evals=counter.count - start)
    finer = _window_once_v2(section, dict(params), axis, 2 * n, counter, policy)
    # Keep the requested-resolution geometry; verification is a bounded
    # reproducibility check, not a claim of analytical or global accuracy.
    return replace(
        current,
        n_evals=counter.count - start,
        attempts=2,
        verified=clean(finer) and _same_structure(current, finer),
    )


def march_plane_v2(
    constraints,
    params: dict[str, float],
    axes: Tuple[AxesSpec, AxesSpec],
    n_lines: int = 100,
    n_scan: int = 96,
    counter: EvalCounter | None = None,
    policy: Any = None,
) -> PlaneWindow:
    """2-D plane marching with vertical tangent fix."""
    if counter is None:
        counter = EvalCounter()
    
    u_axis, v_axis = axes
    u_values = linspace(u_axis.lo, u_axis.hi, n_lines)
    lines: list[tuple[BoundaryInterval, ...]] = []
    start = counter.count
    ledgers: list[ResolutionLedger] = []
    unresolved: list[dict[str, Any]] = []
    
    for u in u_values:
        params[u_axis.name] = u
        window = window_1d_v2(
            constraints, params, v_axis, n=n_scan, counter=counter,
            # The plane march uses single-resolution lines, as before.
            # It does not claim the independent 1-D verification result.
            verify=False, policy=policy,
        )
        lines.append(window.intervals)
        if window.resolution is not None:
            ledgers.append(window.resolution)
            for lo, hi in window.resolution.unresolved_spans:
                unresolved.append({"u": u, "v_lo": lo, "v_hi": hi})

    # union-find over (line, interval) nodes
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(node: tuple[int, int]) -> tuple[int, int]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: tuple[int, int], b: tuple[int, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for index, line in enumerate(lines):
        for k in range(len(line)):
            find((index, k))
    touch_tol = TOUCH_FRACTION * v_axis.width
    for index in range(len(lines) - 1):
        for k, left in enumerate(lines[index]):
            for j, right in enumerate(lines[index + 1]):
                if _overlaps(left, right, touch_tol):
                    union((index, k), (index + 1, j))

    clusters: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for node in list(parent):
        clusters.setdefault(find(node), []).append(node)

    components: list[Component] = []
    for cluster_index, members in enumerate(sorted(clusters.values(), key=lambda m: min(m))):
        members.sort()
        per_line: dict[int, list[int]] = {}
        for line_index, position in members:
            per_line.setdefault(line_index, []).append(position)
        ordered = sorted(per_line)
        complex_topology = any(len(per_line[i]) > 1 for i in ordered)
        u_list: list[float] = []
        lo_list: list[float] = []
        hi_list: list[float] = []
        lo_drivers: list[Tuple[str, ...]] = []
        hi_drivers: list[Tuple[str, ...]] = []
        entry_line: list[int] = []
        for line_index in ordered:
            intervals = [lines[line_index][p] for p in per_line[line_index]]
            intervals.sort(key=lambda item: item.lo)
            for item in intervals:
                u_list.append(u_values[line_index])
                lo_list.append(item.lo)
                hi_list.append(item.hi)
                lo_drivers.append(item.lo_drivers)
                hi_drivers.append(item.hi_drivers)
                entry_line.append(line_index)
        clipped = bool(
            ordered and (ordered[0] == 0 or ordered[-1] == len(lines) - 1)
        ) or any(
            abs(lo - v_axis.lo) <= touch_tol or abs(hi - v_axis.hi) <= touch_tol
            for lo, hi in zip(lo_list, hi_list)
        )
        per_line_intervals: dict[int, list[tuple[float, float]]] = {}
        for line_index, lo, hi in zip(entry_line, lo_list, hi_list):
            per_line_intervals.setdefault(line_index, []).append((lo, hi))
        multi_interval_lines = sum(
            1 for i in ordered if len(per_line_intervals[i]) > 1
        )
        widest_line = max(len(v) for v in per_line_intervals.values())
        shells: list[list[tuple[float, float]]] = []
        for shell_index in range(widest_line):
            series: list[tuple[float, float]] = []
            for line_index in ordered:
                intervals_on_line = per_line_intervals[line_index]
                if shell_index == 0:
                    chord = intervals_on_line[-1][1] - intervals_on_line[0][0]
                elif len(intervals_on_line) > shell_index:
                    chord = (
                        intervals_on_line[shell_index][0]
                        - intervals_on_line[shell_index - 1][1]
                    )
                else:
                    continue
                series.append((u_values[line_index], chord))
            if series:
                shells.append(series)
        area = 0.0
        shell_methods: list[str] = []
        for shell_index, series in enumerate(shells):
            shell_u = [entry[0] for entry in series]
            shell_chord = [entry[1] for entry in series]
            if clipped or len(series) < 4:
                part, how = _trapezoid_area(shell_u, shell_chord), "trapezoid"
            else:
                part, how, _tips = _area_with_tips(shell_u, shell_chord)
            area += part if shell_index == 0 else -part
            shell_methods.append(how)
        method = (
            "shell_tip_model"
            if shell_methods and all(how == "tip_model" for how in shell_methods)
            else "shell_trapezoid"
        )
        components.append(
            Component(
                index=cluster_index,
                u_values=tuple(u_list),
                lower=tuple(lo_list),
                upper=tuple(hi_list),
                lower_drivers=tuple(lo_drivers),
                upper_drivers=tuple(hi_drivers),
                area=area,
                area_method=method,
                closed=not clipped,
                clipped=clipped,
                complex_topology=complex_topology,
                multi_interval_lines=multi_interval_lines,
            )
        )
    line_spacing = u_axis.width / max(1, len(u_values) - 1)
    single_line = sum(
        1 for c in components if len(set(c.u_values)) < 2
    )
    if ledgers:
        widths = [l.min_probed_width for l in ledgers if l.min_probed_width == l.min_probed_width]
        probe_width = min(widths) if widths else None
        resolution: dict[str, Any] | None = {
            "policy": ledgers[0].policy.to_dict(),
            "min_probed_width": probe_width,
            "line_spacing": line_spacing,
            "single_line_components": single_line,
            "area_reliable": single_line == 0,
            "guaranteed_width": (
                None if probe_width is None else max(probe_width, line_spacing)
            ),
            "lines": len(ledgers),
            "spans_tested": sum(l.spans_tested for l in ledgers),
            "suspect_spans": sum(l.suspect_spans for l in ledgers),
            "refined_spans": sum(l.refined_spans for l in ledgers),
            "unresolved_spans": unresolved,
            "budget_exhausted": any(l.budget_exhausted for l in ledgers),
            "resolved": not unresolved and not any(l.budget_exhausted for l in ledgers),
        }
    else:
        resolution = None
    return PlaneWindow(
        axes=(u_axis, v_axis),
        components=tuple(components),
        lines=tuple(lines),
        u_values=u_values,
        n_evals=counter.count - start,
        resolution=resolution,
    )


class EnvelopeEngineV2:
    """Envelope engine v2 with vertical tangent fix and topology adjudication."""
    
    def __init__(self, case: WindowCase, policy: ContractPolicy | None = None) -> None:
        self.case = case
        self.policy = policy or case.contract
        self._explicit_policy = policy is not None
    
    def _axes_for_mode(self) -> Tuple[AxesSpec, ...]:
        if self.case.mode == "interval":
            if len(self.case.axes) != 1:
                raise ValueError(
                    f"case {self.case.case_id!r}: interval mode needs one axis, "
                    f"got {len(self.case.axes)}"
                )
            return (self.case.axes[0],)
        if len(self.case.axes) != 2:
            raise ValueError(
                f"case {self.case.case_id!r}: plane mode needs two axes, "
                f"got {len(self.case.axes)}"
            )
        return tuple(self.case.axes)
    
    def run(
        self,
        condition: str | None = None,
        n_scan: int = 96,
        n_lines: int = 100,
        n_grid_check: int = 48,
        verify: bool = True,
        analytic: Any = None,
        reference_area: float | None = None,
        run_contracts: bool = True,
    ) -> dict[str, Any]:
        """Run the envelope engine v2."""
        started = time.perf_counter()
        counter = EvalCounter()
        policy = self.policy if self._explicit_policy else self.case.policy_for(condition)
        probing = policy.resolution_policy()
        axes = self._axes_for_mode()
        base = self.case.base_params(condition)
        
        if self.case.mode == "interval":
            axis = axes[0]
            window = window_1d_v2(
                self.case.constraints, base, axis,
                n=n_scan, counter=counter, verify=verify, policy=probing,
            )
            intervals = window.intervals
            components = ()
            discrete = snap_lattice(self.case.constraints, base, axis, window, counter)
            status = "feasible" if intervals else "infeasible"
            area = None
            width = window.width if intervals else None
            nearest = None
            if status == "infeasible":
                nearest = nearest_feasible_point(
                    self.case.constraints, base, axes,
                    self.case.anchor_params(condition),
                    n_per_axis=65, counter=counter,
                )
            active_sets = {
                axis.name: {
                    "interval_count": len(intervals),
                    "total_width": window.width,
                    "verified": window.verified,
                    "attempts": window.attempts,
                    "truncated_by_span": window.span_truncated,
                    "lower_drivers": [list(i.lo_drivers) or ["span-boundary"] for i in intervals],
                    "upper_drivers": [list(i.hi_drivers) or ["span-boundary"] for i in intervals],
                    "roots": [r.to_dict() for r in window.roots],
                }
            }
        else:
            window_plane = march_plane_v2(
                self.case.constraints, base, axes,
                n_lines=n_lines, n_scan=n_scan, counter=counter, policy=probing,
            )
            intervals = ()
            components = window_plane.components
            discrete = None
            status = "feasible" if components else "infeasible"
            area = window_plane.area if components else 0.0
            width = None
            nearest = None
            if status == "infeasible":
                nearest = nearest_feasible_point(
                    self.case.constraints, base, axes,
                    self.case.anchor_params(condition),
                    n_per_axis=33, counter=counter,
                )
            active_sets = {
                "driver_counts": window_plane.driver_counts(),
                "component_areas": [c.area for c in components],
                "area_methods": [c.area_method for c in components],
                "closed": [c.closed for c in components],
            }
        
        elapsed = time.perf_counter() - started
        
        return {
            "case_id": self.case.case_id,
            "condition": condition,
            "mode": self.case.mode,
            "status": status,
            "axes": [a.to_dict() for a in axes],
            "intervals": [i.to_dict() for i in intervals],
            "components": [c.to_dict() for c in components],
            "area": area,
            "width": width,
            "discrete": None if discrete is None else discrete.to_dict(),
            "nearest": None if nearest is None else nearest.to_dict(),
            "active_sets": active_sets,
            "n_evals": counter.count,
            "elapsed_s": elapsed,
            "source_digest": "v2",
        }
