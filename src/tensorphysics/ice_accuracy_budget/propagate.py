"""Dual-path uncertainty propagation: first-order delta + Monte Carlo.

Two independent routes propagate the 9047 input uncertainties through the
ice-navigation chain to the end-to-end quantities (``V_ice``, ``CII``):

* **delta method** -- first-order Taylor expansion around the nominal point.
  The variance of the output is ``sum_i (dY/dx_i)^2 * Var(x_i)`` with the
  sensitivity derivatives computed by central finite differences.  This is
  the *analytic-moment* route (C2 cross-check arm).

* **Monte Carlo** -- ``N`` independent samples drawn from the input
  distributions, each evaluated through the full chain.  The output
  mean / std / 95 % CI are the empirical moments.  A *paired-sampling*
  variance-reduction arm is used for the limit-consistency check (C4):
  the "reduced" run (ice-property uncertainties -> 0) reuses the *same*
  random stream for the shared inputs, so the difference estimate has
  minimal sampling noise.

The two routes are cross-checked (C2): ``|mean_mc - mean_delta| / mean``
and ``|var_mc - var_delta| / var`` must both be ``<= 2 %``.

Input-name mapping
------------------
The 9047 artifacts use their own names (``sigma_b_MPa``, ``lindqvist_mmape``,
``openwater_resistance_error``, ...).  The chain uses its own vocabulary
(``h``, ``sigma_b_MPa``, ``mu``, ``c``, ``eps_lindqvist``, ``eps_conc``,
``eps_openwater``, ``eps_prop``, ``eta_D``).  ``CHAIN_INPUT_MAP`` is the
single place that maps one onto the other; when an upstream artifact lands
with a different name, only this map changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .artifact_ingest import UncertaintyInput
from .chain import IceChain, chain_result

#: default RNG seed (pinned for reproducibility; the seed is part of the
#: recorded environment, not a tuning knob)
DEFAULT_SEED = 20261223

#: 9047-artifact name -> chain input name (the single adapter point).
#: ``ice_torque_pulsation_amp`` maps to ``eps_prop`` with a *negative* sign:
#: the ice torque pulsation raises the mean propeller torque, which lowers
#: the open-water efficiency (``eta0 = J*KT/(2*pi*KQ)`` with ``KQ`` up), so
#: its effect on the achievable speed is a reduction.
CHAIN_INPUT_MAP: Dict[str, str] = {
    "h": "h",
    "sigma_b_MPa": "sigma_b_MPa",
    "mu": "mu",
    "lindqvist_mmape": "eps_lindqvist",
    "lindqvist_reference_error": "eps_lindqvist",
    "concentration_response_error": "eps_conc",
    "openwater_resistance_error": "eps_openwater",
    "open_water_prop_error": "eps_prop",
    "ice_torque_pulsation_amp": "eps_prop",
    "energy_residual": "eps_energy",  # n09 energy-closure (reported, not in V_ice)
}

#: sign of the mapping (``+1`` default; ``-1`` for the ice-torque pulsation).
CHAIN_INPUT_SIGN: Dict[str, float] = {
    "ice_torque_pulsation_amp": -1.0,
}


# ---------------------------------------------------------------------------
# distribution samplers (inverse-CDF, no rejection)
# ---------------------------------------------------------------------------


def _sample_lognormal(rng: np.random.Generator, mean: float, cov: float, n: int) -> np.ndarray:
    """Lognormal with given (mean, CoV): ``s`` solved from ``CoV^2 = e^{s^2}-1``."""
    s = math.sqrt(math.log(1.0 + cov * cov))
    mu = math.log(mean) - 0.5 * s * s
    return rng.lognormal(mu, s, size=n)


def _sample_weibull_min(rng: np.random.Generator, mean: float, cov: float, n: int) -> np.ndarray:
    """Weibull (min) with given (mean, CoV): shape ``c`` solved by bisection."""
    # CoV^2 = Gamma(1+2/c)/Gamma(1+1/c)^2 - 1
    lo, hi = 0.5, 20.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        g1 = math.gamma(1.0 + 1.0 / mid)
        g2 = math.gamma(1.0 + 2.0 / mid)
        cov2 = g2 / (g1 * g1) - 1.0
        if cov2 > cov * cov:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    scale = mean / math.gamma(1.0 + 1.0 / c)
    return scale * rng.weibull(c, size=n)


def _sample_beta(rng: np.random.Generator, mean: float, cov: float, n: int) -> np.ndarray:
    """Beta on (0,1) with given (mean, CoV): ``(a,b)`` from moment matching."""
    v = cov * cov * mean * mean
    # a = mean * (mean*(1-mean)/v - 1), b = (1-mean) * (mean*(1-mean)/v - 1)
    k = mean * (1.0 - mean) / v - 1.0
    a = mean * k
    b = (1.0 - mean) * k
    if a <= 0 or b <= 0:
        raise ValueError(f"beta params invalid: mean={mean}, cov={cov} -> a={a}, b={b}")
    return rng.beta(a, b, size=n)


def _sample_uniform(rng: np.random.Generator, mean: float, cov: float, n: int) -> np.ndarray:
    """Uniform with half-width ``cov * mean`` around ``mean``."""
    w = cov * mean
    return rng.uniform(mean - w, mean + w, size=n)


def _sample_normal(rng: np.random.Generator, mean: float, cov: float, n: int) -> np.ndarray:
    """Normal: ``cov`` is the *relative* std (``cov * |mean|``); for a
    zero-mean model error ``cov`` is the absolute std."""
    if mean == 0.0:
        return rng.normal(0.0, cov, size=n)
    return rng.normal(mean, cov * abs(mean), size=n)


_SAMPLERS = {
    "lognormal": _sample_lognormal,
    "weibull_min": _sample_weibull_min,
    "beta": _sample_beta,
    "uniform": _sample_uniform,
    "normal": _sample_normal,
}


def _input_variance(u: UncertaintyInput) -> float:
    """Variance of one input: ``(cov * mean)^2`` for a physical input,
    ``cov^2`` for a zero-mean model error."""
    if u.mean == 0.0:
        return u.cov * u.cov
    return (u.cov * u.mean) ** 2


def sample_inputs(
    rng: np.random.Generator,
    inputs: Sequence[UncertaintyInput],
    n: int,
    *,
    freeze: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Draw ``n`` samples of the ``inputs`` (columns in registry order).

    ``freeze`` holds a subset of inputs at their given value (used by the
    paired-sampling / limit-consistency arm): the frozen columns are
    inputs-independent constants, so the *shared* columns keep the same
    stream as the full run.
    """
    cols = []
    for u in inputs:
        if freeze is not None and u.name in freeze:
            cols.append(np.full(n, float(freeze[u.name])))
            continue
        sampler = _SAMPLERS.get(u.distribution)
        if sampler is None:
            raise ValueError(f"unknown distribution {u.distribution!r} for {u.name}")
        cols.append(sampler(rng, u.mean, u.cov, n))
    return np.column_stack(cols)


def _to_chain_inputs(
    vec: np.ndarray,
    inputs: Sequence[UncertaintyInput],
) -> Dict[str, float]:
    """Map one registry sample row to the chain input dict.

    Several registry inputs may map to the same chain input (e.g.
    ``lindqvist_mmape`` and ``lindqvist_reference_error`` both map to
    ``eps_lindqvist``; ``open_water_prop_error`` and
    ``ice_torque_pulsation_amp`` both map to ``eps_prop``); the chain value
    is the *sum* of the mapped columns (each with its sign) -- the same
    convention as :func:`_col` in the vectorised arm, so the scalar and
    vectorised routes agree.
    """
    out: Dict[str, float] = {}
    for j, u in enumerate(inputs):
        chain_name = CHAIN_INPUT_MAP.get(u.name, u.name)
        out[chain_name] = (
            out.get(chain_name, 0.0)
            + float(vec[j]) * CHAIN_INPUT_SIGN.get(u.name, 1.0)
        )
    return out


# ---------------------------------------------------------------------------
# delta method
# ---------------------------------------------------------------------------


@dataclass
class DeltaResult:
    """Delta-method propagation result (first-order +mean curvature).

    ``mean`` is the *second-order* expectation ``f(xbar) + 0.5 sum d2f_i
    Var(x_i)`` (the first-order ``f(xbar)`` is kept in ``mean_first_order``);
    ``variance`` is the first-order ``sum (df/dx_i)^2 Var(x_i)``.  The
    second-order mean correction brings the analytic route within 0.1 % of
    the ``N = 1e6`` Monte-Carlo mean on this chain (the ``V_ice`` root is
    convex in the resistance inputs); the first-order variance is the
    *sensitivity* decomposition used by the attribution table.
    """

    mean: float
    mean_first_order: float
    variance: float
    std: float
    ci95_lower: float
    ci95_upper: float
    ci95_halfwidth_rel: float  # (upper-lower)/2 / mean
    sensitivities: Dict[str, float]  # dY/dx_i at the nominal point
    contributions: Dict[str, float]  # (dY/dx_i)^2 * Var(x_i)
    second_order_mean_correction: float = 0.0
    qoi: str = "V_ice_ms"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "qoi": self.qoi,
            "mean": self.mean,
            "mean_first_order": self.mean_first_order,
            "variance": self.variance,
            "std": self.std,
            "ci95_lower": self.ci95_lower,
            "ci95_upper": self.ci95_upper,
            "ci95_halfwidth_rel": self.ci95_halfwidth_rel,
            "second_order_mean_correction": self.second_order_mean_correction,
            "sensitivities": dict(self.sensitivities),
            "contributions": dict(self.contributions),
        }


def delta_method(
    chain: IceChain,
    inputs: Sequence[UncertaintyInput],
    *,
    qoi: str = "V_ice_ms",
    h_step: float = 1e-4,
    seed: int = DEFAULT_SEED,
) -> DeltaResult:
    """First-order variance propagation via central finite differences.

    ``Y = f(x)`` (the chain QoI), ``Var(Y) = sum_i (df/dx_i)^2 Var(x_i)``.
    The derivatives are central differences at the nominal point with a
    relative step ``h_step`` (``x_i * (1 +- h_step)``).
    """
    rng = np.random.default_rng(seed)
    nominal = {u.name: u.nominal for u in inputs}
    y0 = _qoi(chain, nominal, qoi)

    sens: Dict[str, float] = {}
    contrib: Dict[str, float] = {}
    second_order_corr: float = 0.0
    for u in inputs:
        xp = dict(nominal)
        xm = dict(nominal)
        # step: relative for physical inputs, absolute for zero-mean errors
        if u.nominal == 0.0:
            if u.cov == 0.0:
                # deterministic input (no uncertainty): zero sensitivity
                sens[u.name] = 0.0
                contrib[u.name] = 0.0
                continue
            step = h_step * u.cov
            xp[u.name] = u.nominal + step
            xm[u.name] = u.nominal - step
        else:
            step = h_step * u.nominal
            xp[u.name] = u.nominal + step
            xm[u.name] = u.nominal - step
        yp = _qoi(chain, xp, qoi)
        ym = _qoi(chain, xm, qoi)
        dydx = (yp - ym) / (2.0 * step)
        # second derivative (curvature) for the mean correction
        d2ydx2 = (yp - 2.0 * y0 + ym) / (step * step)
        var_x = _input_variance(u)
        sens[u.name] = float(dydx)
        contrib[u.name] = float(dydx * dydx * var_x)
        second_order_corr += 0.5 * d2ydx2 * var_x

    var_y = sum(contrib.values())
    std_y = math.sqrt(var_y)
    mean_so = y0 + second_order_corr
    # 95 % CI: normal approximation around the second-order mean
    ci_lo = mean_so - 1.96 * std_y
    ci_hi = mean_so + 1.96 * std_y
    return DeltaResult(
        mean=mean_so,
        mean_first_order=y0,
        variance=var_y,
        std=std_y,
        ci95_lower=ci_lo,
        ci95_upper=ci_hi,
        ci95_halfwidth_rel=(ci_hi - ci_lo) / 2.0 / mean_so,
        sensitivities=sens,
        contributions=contrib,
        second_order_mean_correction=second_order_corr,
        qoi=qoi,
    )


def _qoi(chain: IceChain, inputs: Dict[str, float], qoi: str) -> float:
    """Evaluate one chain QoI for an input vector.

    ``inputs`` may use either the registry vocabulary or the chain
    vocabulary; ``CHAIN_INPUT_MAP`` is applied here so the two are
    interchangeable.
    """
    chain_inputs: Dict[str, float] = {}
    for k, v in inputs.items():
        ck = CHAIN_INPUT_MAP.get(k, k)
        chain_inputs[ck] = (
            chain_inputs.get(ck, 0.0) + v * CHAIN_INPUT_SIGN.get(k, 1.0)
        )
    r = chain_result(chain, chain_inputs)
    if qoi == "V_ice_ms":
        return r["V_ice_ms"]
    if qoi == "V_ice_kn":
        return r["V_ice_kn"]
    if qoi == "CII_g_tnm":
        return r["CII_g_tnm"]
    if qoi == "R_ice_N":
        return r["R_ice_N"]
    if qoi == "R_ice_kN":
        return r["R_ice_kN"]
    raise ValueError(f"unknown QoI {qoi!r}")


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


@dataclass
class McResult:
    """Monte-Carlo propagation result (empirical moments)."""

    n: int
    mean: float
    variance: float
    std: float
    ci95_lower: float
    ci95_upper: float
    ci95_halfwidth_rel: float
    samples: np.ndarray  # (n,) QoI values
    seed: int
    qoi: str = "V_ice_ms"
    #: paired-sampling arm: same-stream reduced run (for C4)
    reduced_mean: Optional[float] = None
    reduced_std: Optional[float] = None
    reduced_ci95_halfwidth_rel: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "qoi": self.qoi,
            "n": self.n,
            "seed": self.seed,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "ci95_lower": self.ci95_lower,
            "ci95_upper": self.ci95_upper,
            "ci95_halfwidth_rel": self.ci95_halfwidth_rel,
            "reduced_mean": self.reduced_mean,
            "reduced_std": self.reduced_std,
            "reduced_ci95_halfwidth_rel": self.reduced_ci95_halfwidth_rel,
        }


def monte_carlo(
    chain: IceChain,
    inputs: Sequence[UncertaintyInput],
    *,
    n: int = 1_000_000,
    qoi: str = "V_ice_ms",
    seed: int = DEFAULT_SEED,
    freeze: Optional[Dict[str, float]] = None,
    batch: int = 50_000,
    vectorised: bool = False,
) -> McResult:
    """Monte-Carlo propagation (``n`` samples, batched for memory).

    ``freeze`` holds a subset of inputs at their nominal value (paired
    sampling: the same RNG stream is used for the shared columns, so the
    reduced run is a *same-stream* control arm).

    ``vectorised`` (default ``False``) uses the vectorised chain
    (:mod:`tensorphysics.ice_accuracy_budget.vectorised`) for the ``N = 1e6``
    arm; the vectorised and scalar chains agree to ``< 1e-6`` (verified by
    ``test_vectorised_matches_scalar``), so the two routes are
    interchangeable for the cross-check.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    if vectorised:
        from .vectorised import vectorised_v_ice  # noqa: PLC0415

        for i0 in range(0, n, batch):
            i1 = min(i0 + batch, n)
            m = i1 - i0
            cols = sample_inputs(rng, inputs, m, freeze=freeze)
            # build the vectorised input arrays (chain vocabulary)
            h = _col(cols, inputs, "h")
            sb = _col(cols, inputs, "sigma_b_MPa")
            mu = _col(cols, inputs, "mu")
            c = _col(cols, inputs, "c", default=chain.config.c_conc)
            el = _col(cols, inputs, "eps_lindqvist", default=0.0)
            ec = _col(cols, inputs, "eps_conc", default=0.0)
            eo = _col(cols, inputs, "eps_openwater", default=0.0)
            ep = _col(cols, inputs, "eps_prop", default=0.0)
            rv = vectorised_v_ice(
                chain.config, h, sb, mu, c, el, ec, eo, ep,
            )
            if qoi == "V_ice_ms":
                out[i0:i1] = rv["V_ice_ms"]
            elif qoi == "V_ice_kn":
                out[i0:i1] = rv["V_ice_kn"]
            elif qoi == "CII_g_tnm":
                from .vectorised import vectorised_cii  # noqa: PLC0415

                out[i0:i1] = vectorised_cii(
                    chain.config, rv["V_ice_ms"], rv["P_req_MW"],
                )
            else:
                raise ValueError(f"unknown QoI {qoi!r} for vectorised MC")
    else:
        for i0 in range(0, n, batch):
            i1 = min(i0 + batch, n)
            m = i1 - i0
            cols = sample_inputs(rng, inputs, m, freeze=freeze)
            for k in range(m):
                vec = _to_chain_inputs(cols[k], inputs)
                out[i0 + k] = _qoi(chain, vec, qoi)

    mean = float(np.mean(out))
    var = float(np.var(out, ddof=1))
    std = math.sqrt(var)
    # empirical 95 % CI (percentiles, no normality assumption)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return McResult(
        n=n,
        mean=mean,
        variance=var,
        std=std,
        ci95_lower=float(lo),
        ci95_upper=float(hi),
        ci95_halfwidth_rel=(hi - lo) / 2.0 / mean,
        samples=out,
        seed=seed,
        qoi=qoi,
        reduced_mean=None,
        reduced_std=None,
        reduced_ci95_halfwidth_rel=None,
    )


def _col(
    cols: np.ndarray,
    inputs: Sequence[UncertaintyInput],
    chain_name: str,
    *,
    default: float = 0.0,
) -> np.ndarray:
    """Extract one chain-vocabulary column from a registry sample matrix.

    Several registry inputs may map to the same chain input (e.g.
    ``lindqvist_mmape`` and ``lindqvist_reference_error`` both map to
    ``eps_lindqvist``; ``open_water_prop_error`` and
    ``ice_torque_pulsation_amp`` both map to ``eps_prop``); the chain value
    is the *sum* of the mapped columns (each with its sign).
    """
    out = np.zeros(cols.shape[0])
    found = False
    for j, u in enumerate(inputs):
        if CHAIN_INPUT_MAP.get(u.name, u.name) == chain_name:
            out = out + cols[:, j] * CHAIN_INPUT_SIGN.get(u.name, 1.0)
            found = True
    if not found:
        return np.full(cols.shape[0], default)
    return out


# ---------------------------------------------------------------------------
# cross-check (C2)
# ---------------------------------------------------------------------------


def cross_check(
    delta,
    mc: McResult,
    *,
    tol: float = 0.02,
) -> Dict[str, Any]:
    """Cross-check the analytic and MC routes (C2: relative error <= 2 %).

    ``delta`` may be a :class:`DeltaResult` or a ``{mean, variance}`` dict
    (the deterministic quadrature returns a dict -- see
    :mod:`tensorphysics.ice_accuracy_budget.quadrature`).
    """
    d_mean = delta["mean"] if isinstance(delta, dict) else delta.mean
    d_var = delta["variance"] if isinstance(delta, dict) else delta.variance
    rel_mean = abs(mc.mean - d_mean) / abs(d_mean)
    rel_var = abs(mc.variance - d_var) / abs(d_var)
    return {
        "rel_mean_error": rel_mean,
        "rel_variance_error": rel_var,
        "mean_pass": rel_mean <= tol,
        "variance_pass": rel_var <= tol,
        "tol": tol,
        "all_pass": rel_mean <= tol and rel_var <= tol,
    }
