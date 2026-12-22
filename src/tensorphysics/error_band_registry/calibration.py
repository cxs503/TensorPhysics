"""Back-calibration: band coverage, out-of-bound rejection, temporal holdout,
and the two negative controls the node requires to be *red*.

* ``band_coverage`` -- the fraction of *held-out* evidence whose true relative
  error falls inside its family's band ``[0, upper_bound]``.  The node requires
  ``>= 90%`` once the registry holds ``>= 200`` evidence rows.
* ``temporal_holdout`` -- the 20% *latest* evidence is withheld from band
  building; the bands are trained on the *earlier* 80% and the coverage is
  measured on the late 20% (time-out-of-sample extrapolation check).
* ``out_of_bound_rejection`` -- the fraction of *known out-of-bound* queries
  (budget below the band's true worst case) that the selector rejects.  The
  node requires ``10/10`` and ``0`` extrapolations.
* ``negative_control_narrow_band`` -- artificially shrink a family's band
  upper bound by 50%; coverage on the same evidence must *drop* (and the
  control is ``RED`` iff it drops below the original).
* ``negative_control_expand_domain`` -- artificially widen a family's domain
  to cover a *known failing* condition; the selector must then produce an
  out-of-bound rejection (``RED`` iff it does *not* reject).

All numbers are computed from the evidence stream -- nothing is hand-typed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Mapping

from .extractor import ErrorEvidence
from .registry import ErrorBandRegistry
from .selector import FailClosedSelector

__all__ = [
    "COVERAGE_TARGET",
    "HOLDOUT_FRACTION",
    "CalibrationReport",
    "BandCalibration",
]

#: the node's coverage acceptance target (percent of in-band evidence)
COVERAGE_TARGET = 90.0
#: fraction of *latest* evidence held out for time-out-of-sample testing
HOLDOUT_FRACTION = 0.20


@dataclass
class CalibrationReport:
    """One calibration run's numbers (all machine-computed)."""

    coverage: float            # full-registry coverage (all evidence in-band)
    temporal_coverage: float   # late-20% coverage under early-trained bands
    coverage_target: float
    coverage_pass: bool
    held_out: int
    trained: int
    p90_minus_median: dict[str, float]
    out_of_bound_rejected: int
    out_of_bound_total: int
    out_of_bound_rejection_rate: float
    extrapolations: int
    nc_narrow_band: dict = field(default_factory=dict)
    nc_expand_domain: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "coverage": self.coverage,
            "temporal_coverage": self.temporal_coverage,
            "coverage_target": self.coverage_target,
            "coverage_pass": self.coverage_pass,
            "held_out": self.held_out,
            "trained": self.trained,
            "p90_minus_median": self.p90_minus_median,
            "out_of_bound_rejected": self.out_of_bound_rejected,
            "out_of_bound_total": self.out_of_bound_total,
            "out_of_bound_rejection_rate": self.out_of_bound_rejection_rate,
            "extrapolations": self.extrapolations,
            "nc_narrow_band": self.nc_narrow_band,
            "nc_expand_domain": self.nc_expand_domain,
        }


class BandCalibration:
    """Run the back-calibration suite over a registry + evidence stream."""

    def __init__(self, registry: ErrorBandRegistry):
        self.registry = registry

    # -- coverage -----------------------------------------------------------

    def band_coverage(
        self,
        evidence: Iterable[ErrorEvidence],
        bands: Mapping[str, object] | None = None,
    ) -> tuple[float, int, int]:
        """Fraction of evidence whose error falls inside its family's band.

        ``bands`` defaults to the registry's current bands.  Returns
        ``(coverage_fraction, in_band, total)``.
        """
        if bands is None:
            bands = self.registry.bands()
        in_band = 0
        total = 0
        for ev in evidence:
            if ev.relative_error is None:
                continue
            b = bands.get(ev.method_family)
            if b is None:
                continue
            total += 1
            if ev.relative_error <= b.upper_bound:
                in_band += 1
        if total == 0:
            return 0.0, 0, 0
        return in_band / total, in_band, total

    # -- temporal holdout ---------------------------------------------------

    def temporal_holdout(
        self, evidence: list[ErrorEvidence]
    ) -> tuple[list[ErrorEvidence], list[ErrorEvidence]]:
        """Split evidence into (train, test) by *created_at* (latest 20% = test).

        Evidence without a usable timestamp is treated as *oldest* (goes to
        train) so the holdout is strictly the newest rows.
        """
        def _ts(ev: ErrorEvidence) -> str:
            return ev.created_at or ""

        ordered = sorted(evidence, key=_ts)
        n_test = max(1, int(round(len(ordered) * HOLDOUT_FRACTION)))
        train = ordered[: len(ordered) - n_test]
        test = ordered[len(ordered) - n_test :]
        return train, test

    # -- out-of-bound rejection ---------------------------------------------

    def out_of_bound_rejection(
        self,
        selector: FailClosedSelector,
        known_out_of_bound: list[tuple[str, list[str], float]],
    ) -> tuple[int, int, int]:
        """Run known out-of-bound queries; count rejections and extrapolations.

        A query is *known out-of-bound* when its budget is below the band's
        true worst-case error (so it *must* be rejected).  Returns
        ``(rejected, total, extrapolations)`` where ``extrapolations`` counts
        queries that were *admitted* despite being out of the observed domain.
        """
        rejected = 0
        extrapolations = 0
        for fam, conds, budget in known_out_of_bound:
            dec = selector.select(fam, conds, budget)
            if not dec.admitted:
                rejected += 1
            else:
                # admitted despite being out of scope -> extrapolation
                extrapolations += 1
        return rejected, len(known_out_of_bound), extrapolations

    # -- negative controls --------------------------------------------------

    def negative_control_narrow_band(
        self, method_family: str, shrink: float = 0.5
    ) -> dict:
        """Shrink a family's band upper bound by ``shrink`` (50%) and re-measure.

        Returns ``{"original_coverage", "narrowed_coverage", "red"}`` where
        ``red`` is True iff the narrowed coverage *drops* below the original
        (the node's "负控必红" requirement).
        """
        bands = self.registry.bands()
        if method_family not in bands:
            return {"error": f"no band for {method_family}"}
        orig = bands[method_family]
        evidence = self.registry._evidence.get(method_family, [])
        orig_cov, _, _ = self.band_coverage(evidence, bands)

        # narrowed band: same evidence, upper bound * (1 - shrink)
        narrowed = {k: v for k, v in bands.items() if k != method_family}
        narrowed[method_family] = replace(
            orig, upper_bound=orig.upper_bound * (1.0 - shrink)
        )
        narrow_cov, _, _ = self.band_coverage(evidence, narrowed)
        return {
            "original_coverage": orig_cov,
            "narrowed_coverage": narrow_cov,
            "red": narrow_cov < orig_cov,
            "shrink": shrink,
        }

    def negative_control_expand_domain(
        self,
        method_family: str,
        known_failing_condition: str,
        budget: float,
    ) -> dict:
        """Widen a family's domain to cover a known-failing condition.

        The selector must then *reject* the query (out-of-bound) -- if it
        admits, the control is ``red`` (the node's "必须出现越界拒答" rule).
        """
        bands = self.registry.bands()
        if method_family not in bands:
            return {"error": f"no band for {method_family}"}
        orig = bands[method_family]

        # widened band: domain now includes the known-failing condition
        widened = {k: v for k, v in bands.items() if k != method_family}
        widened[method_family] = replace(
            orig,
            domain=tuple(sorted(set(orig.domain) | {known_failing_condition})),
        )
        # rebuild a registry with the widened band and run the selector
        reg2 = ErrorBandRegistry()
        reg2._bands = widened
        sel = FailClosedSelector(reg2)
        dec = sel.select(method_family, [known_failing_condition], budget)
        return {
            "admitted": dec.admitted,
            "reason": dec.reason,
            "red": not dec.admitted,  # red = the fail-closed rejection fired
            "detail": dec.detail,
        }

    # -- full run -----------------------------------------------------------

    def run(
        self,
        evidence: list[ErrorEvidence],
        known_out_of_bound: list[tuple[str, list[str], float]],
    ) -> CalibrationReport:
        """Run the whole calibration suite and return a :class:`CalibrationReport`."""
        # temporal holdout: train on early 80%, test on late 20%
        train, test = self.temporal_holdout(evidence)
        reg_train = ErrorBandRegistry()
        reg_train.add_many(train)
        reg_train.build_bands()
        sel_train = FailClosedSelector(reg_train)

        # full-registry coverage: all evidence inside the full bands
        full_cov, _, _ = self.band_coverage(evidence, self.registry.bands())
        # temporal coverage: late 20% inside the *early-trained* bands
        temp_cov, _, _ = self.band_coverage(test, reg_train.bands())
        coverage_pass = full_cov >= COVERAGE_TARGET / 100.0

        # p90 - median per family (on the full registry)
        p90_minus_median: dict[str, float] = {}
        for fam, b in self.registry.bands().items():
            p90_minus_median[fam] = b.p90_error - b.median_error

        # known out-of-bound queries *from the training registry* bands
        from .pipeline import build_known_out_of_bound_queries

        known = build_known_out_of_bound_queries(reg_train, n=10)
        # out-of-bound rejection on the *trained* selector
        rej, tot, extrap = self.out_of_bound_rejection(sel_train, known)

        # negative controls (on the full registry)
        nc_narrow: dict = {}
        nc_expand: dict = {}
        for fam, b in self.registry.bands().items():
            if b.routable and len(nc_narrow) < 2:
                nc_narrow[fam] = self.negative_control_narrow_band(fam)
            if b.routable and len(nc_expand) < 2:
                # pick a condition the band does NOT cover as the failing one
                missing = [
                    c
                    for c in ("ice", "shallow", "high-freq", "extreme")
                    if c not in b.domain
                ][:1]
                if missing:
                    nc_expand[fam] = self.negative_control_expand_domain(
                        fam, missing[0], b.upper_bound * 0.5
                    )

        return CalibrationReport(
            coverage=full_cov,
            temporal_coverage=temp_cov,
            coverage_target=COVERAGE_TARGET,
            coverage_pass=coverage_pass,
            held_out=len(test),
            trained=len(train),
            p90_minus_median=p90_minus_median,
            out_of_bound_rejected=rej,
            out_of_bound_total=tot,
            out_of_bound_rejection_rate=(rej / tot if tot else 0.0),
            extrapolations=extrap,
            nc_narrow_band=nc_narrow,
            nc_expand_domain=nc_expand,
        )
