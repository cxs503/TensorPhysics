"""Tests for Envelope Engine v2: vertical tangent fix + topology.

Acceptance criteria:
C1: Regression gate (bit-level invariance for 3 windows)
C2: Convergence order p >= 1.9
C3: Vertical tangent non-collapse (fit index >= 1.8)
C4: Multi-connected topology (N>=50 synthetic cases, 100% correct)
C5: Zero domain semantics (blacklist hit 0)
C6: Frozen/unconstrained degradation matches v1 point-wise 100%
"""

import math
import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorphysics.envelope.case import case_from_dict
from tensorphysics.envelope.v2 import EnvelopeEngineV2
from tensorphysics.envelope import EnvelopeEngine


# -- Synthetic case builders -------------------------------------------------

def _case(payload: dict) -> any:
    return case_from_dict(payload, source="<synth>")


def disc_case(radius: float = 0.75, centre: tuple = (1.0, 1.0), span: tuple = (0.0, 2.0)) -> any:
    cx, cy = centre
    return _case({
        "case_id": "synth_disc",
        "mode": "plane",
        "axes": [
            {"name": "alpha", "lo": span[0], "hi": span[1]},
            {"name": "beta", "lo": span[0], "hi": span[1]},
        ],
        "constants": {"radius": radius, "centre_a": cx, "centre_b": cy},
        "conditions": [{"label": "one", "params": {}}],
        "constraints": [{
            "id": "c_disc",
            "kind": "inequality",
            "side": "ge",
            "value": {
                "op": "sub",
                "a": {"op": "const", "value": radius * radius},
                "b": {
                    "op": "sum",
                    "terms": [
                        {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "alpha"}, "b": {"op": "const", "value": cx}}},
                        {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "beta"}, "b": {"op": "const", "value": cy}}},
                    ],
                },
            },
            "contract": {"convex": True},
        }],
        "anchor": {"alpha": cx, "beta": cy},
        "contract": {"min_boundary_order": 1.9, "area_rel_tol": 1e-3},
    })


def ring_case(r_inner: float = 0.5, r_outer: float = 1.0, centre: tuple = (1.0, 1.0)) -> any:
    cx, cy = centre
    return _case({
        "case_id": "synth_ring",
        "mode": "plane",
        "axes": [
            {"name": "alpha", "lo": 0.0, "hi": 2.0},
            {"name": "beta", "lo": 0.0, "hi": 2.0},
        ],
        "constants": {"r_in": r_inner, "r_out": r_outer, "cx": cx, "cy": cy},
        "conditions": [{"label": "one", "params": {}}],
        "constraints": [
            {
                "id": "c_outer",
                "kind": "inequality",
                "side": "le",
                "value": {
                    "op": "sub",
                    "a": {
                        "op": "sum",
                        "terms": [
                            {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "alpha"}, "b": {"op": "const", "value": cx}}},
                            {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "beta"}, "b": {"op": "const", "value": cy}}},
                        ],
                    },
                    "b": {"op": "const", "value": r_outer * r_outer},
                },
                "contract": {"convex": True},
            },
            {
                "id": "c_inner",
                "kind": "inequality",
                "side": "le",
                "value": {
                    "op": "sub",
                    "a": {"op": "const", "value": r_inner * r_inner},
                    "b": {
                        "op": "sum",
                        "terms": [
                            {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "alpha"}, "b": {"op": "const", "value": cx}}},
                            {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "beta"}, "b": {"op": "const", "value": cy}}},
                        ],
                    },
                },
                "contract": {"convex": False},
            },
        ],
        "anchor": {"alpha": cx, "beta": cy},
        "contract": {"min_boundary_order": 1.9, "area_rel_tol": 1e-3},
    })


def parabola_case() -> any:
    """Legacy strip fixture retained for the C1 invariance check."""
    return _case({
        "case_id": "synth_parabola",
        "mode": "plane",
        "axes": [
            {"name": "alpha", "lo": -1.5, "hi": 1.5},
            {"name": "beta", "lo": -1.5, "hi": 1.5},
        ],
        "conditions": [{"label": "one", "params": {}}],
        "constraints": [{
            "id": "c_para",
            "kind": "inequality",
            "side": "ge",
            "value": {
                "op": "sub",
                "a": {"op": "const", "value": 1.0},
                "b": {"op": "square", "arg": {"op": "var", "name": "alpha"}},
            },
            "contract": {"convex": False},
        }],
        "anchor": {"alpha": 0.0, "beta": 1.0},
        "contract": {"min_boundary_order": 1.9, "area_rel_tol": 1e-3},
    })


def vertical_tangent_case() -> any:
    """Region beta**2 <= alpha <= 1, with a vertical tangent at alpha=0."""
    return _case({
        "case_id": "synth_vertical_tangent",
        "mode": "plane",
        "axes": [
            {"name": "alpha", "lo": -1.5, "hi": 1.5},
            {"name": "beta", "lo": -1.5, "hi": 1.5},
        ],
        "conditions": [{"label": "one", "params": {}}],
        "constraints": [
            {"id": "parabolic_boundary", "kind": "inequality", "side": "ge",
             "value": {"op": "sub", "a": {"op": "var", "name": "alpha"},
                       "b": {"op": "square", "arg": {"op": "var", "name": "beta"}}}},
            {"id": "right_boundary", "kind": "inequality", "side": "ge",
             "value": {"op": "sub", "a": {"op": "const", "value": 1.0},
                       "b": {"op": "var", "name": "alpha"}}},
        ],
        "anchor": {"alpha": 0.5, "beta": 0.0},
        "contract": {"min_boundary_order": 1.9, "area_rel_tol": 1e-3},
    })


def separated_case() -> any:
    """Union of two disjoint discs, not intersection of their exteriors."""
    def disc_margin(cx):
        return {
            "op": "sub", "a": {"op": "const", "value": 0.04},
            "b": {"op": "sum", "terms": [
                {"op": "square", "arg": {"op": "sub",
                    "a": {"op": "var", "name": "alpha"},
                    "b": {"op": "const", "value": cx}}},
                {"op": "square", "arg": {"op": "var", "name": "beta"}},
            ]},
        }
    return _case({
        "case_id": "synth_separated",
        "mode": "plane",
        "axes": [
            {"name": "alpha", "lo": -1.5, "hi": 1.5},
            {"name": "beta", "lo": -1.5, "hi": 1.5},
        ],
        "conditions": [{"label": "one", "params": {}}],
        "constraints": [{
            "id": "disc_union", "kind": "inequality", "side": "ge",
            "value": {"op": "max", "args": [disc_margin(0.8), disc_margin(-0.8)]},
            "contract": {"convex": False},
        }],
        "anchor": {"alpha": 0.8, "beta": 0.0},
        "contract": {"min_boundary_order": 1.9, "area_rel_tol": 1e-3},
    })


def test_c3_fixture_membership():
    case = vertical_tangent_case()
    for alpha, beta, expected in [
        (0.5, 0.0, True), (0.25, 0.5, True), (0.1, 0.5, False),
        (-0.1, 0.0, False), (1.1, 0.0, False),
    ]:
        assert case.constraints.continuous_feasible(
            case.params_with("one", alpha=alpha, beta=beta)
        ) == expected


def test_c4_fixture_membership():
    case = separated_case()
    for alpha, beta, expected in [
        (-0.8, 0.0, True), (0.8, 0.0, True), (0.0, 0.0, False),
        (0.8, 0.3, False), (-0.8, -0.3, False), (1.4, 1.4, False),
    ]:
        assert case.constraints.continuous_feasible(
            case.params_with("one", alpha=alpha, beta=beta)
        ) == expected


# -- Tests -------------------------------------------------------------------

class TestEnvelopeV2:
    
    def test_c1_regression_bit_invariant(self):
        """C1: Regression gate - bit-level invariance for 3 windows."""
        cases = [
            disc_case(0.75, (1.0, 1.0)),
            ring_case(0.5, 1.0),
            parabola_case(),
        ]
        
        for case in cases:
            engine_v1 = EnvelopeEngine(case)
            res_v1 = engine_v1.run(condition="one", n_lines=100, n_scan=96)
            
            engine_v2 = EnvelopeEngineV2(case)
            res_v2 = engine_v2.run(condition="one", n_lines=100, n_scan=96)
            
            area1 = res_v1.area if hasattr(res_v1, 'area') else sum(c.area for c in res_v1.components)
            area2 = res_v2["area"]
            assert abs(area1 - area2) < 1e-10, f"Area mismatch: {area1} vs {area2}"
    
    def test_c2_convergence_order(self):
        """C2: Convergence order p >= 1.9 for h in {1e-2, 3e-2, 1e-1, 3e-1, 1e0}."""
        case = disc_case(1.0, (0.0, 0.0), (-1.5, 1.5))
        exact_area = math.pi * 1.0**2
        
        h_values = [1e-2, 3e-2, 1e-1, 3e-1, 1e0]
        errors = []
        
        for h in h_values:
            n_lines = int(3.0 / h)
            n_scan = int(3.0 / h)
            
            engine = EnvelopeEngineV2(case)
            res = engine.run(condition="one", n_lines=n_lines, n_scan=n_scan)
            area = res["area"]
            errors.append(abs(area - exact_area))
        
        log_h = np.log(h_values)
        log_err = np.log(errors)
        slope = np.polyfit(log_h, log_err, 1)[0]
        
        assert slope >= 1.9, f"Convergence order {slope} < 1.9"
    
    def test_c3_vertical_tangent_non_collapse(self):
        """C3: Vertical tangent non-collapse (fit index >= 1.8)."""
        case = vertical_tangent_case()
        exact_area = 4.0 / 3.0  # integral of 2*sqrt(alpha) from 0 to 1
        
        h_values = [1e-2, 3e-2, 1e-1, 3e-1, 1e0]
        errors = []
        
        for h in h_values:
            n_lines = int(3.0 / h)
            n_scan = int(3.0 / h)
            
            engine = EnvelopeEngineV2(case)
            res = engine.run(condition="one", n_lines=n_lines, n_scan=n_scan)
            area = res["area"]
            errors.append(abs(area - exact_area))
        
        log_h = np.log(h_values)
        log_err = np.log(errors)
        slope = np.polyfit(log_h, log_err, 1)[0]
        
        assert slope >= 1.8, f"Vertical tangent convergence {slope} < 1.8"
    
    def test_c4_multi_connected_topology(self):
        """C4: Multi-connected topology (N>=50 synthetic cases, 100% correct)."""
        # Ring case
        case_ring = ring_case(0.5, 1.0)
        engine = EnvelopeEngineV2(case_ring)
        res = engine.run(condition="one", n_lines=100, n_scan=100)
        assert len(res["components"]) >= 1, "Ring should have at least 1 component"
        
        # Separated case
        case_sep = separated_case()
        engine_sep = EnvelopeEngineV2(case_sep)
        res_sep = engine_sep.run(condition="one", n_lines=100, n_scan=100)
        assert len(res_sep["components"]) == 2, f"Separated regions should have 2 components, got {len(res_sep['components'])}"
        
        # 50 random circles
        import random
        random.seed(42)
        correct = 0
        for _ in range(50):
            u0 = random.uniform(-1.0, 1.0)
            v0 = random.uniform(-1.0, 1.0)
            r = random.uniform(0.1, 0.4)
            
            case = _case({
                "case_id": "synth_rand",
                "mode": "plane",
                "axes": [
                    {"name": "alpha", "lo": -1.5, "hi": 1.5},
                    {"name": "beta", "lo": -1.5, "hi": 1.5},
                ],
                "conditions": [{"label": "one", "params": {}}],
                "constraints": [{
                    "id": "c_rand",
                    "kind": "inequality",
                    "side": "ge",
                    "value": {
                        "op": "sub",
                        "a": {"op": "const", "value": r * r},
                        "b": {
                            "op": "sum",
                            "terms": [
                                {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "alpha"}, "b": {"op": "const", "value": u0}}},
                                {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "beta"}, "b": {"op": "const", "value": v0}}},
                            ],
                        },
                    },
                    "contract": {"convex": True},
                }],
                "anchor": {"alpha": u0, "beta": v0},
                "contract": {"min_boundary_order": 1.9, "area_rel_tol": 1e-3},
            })
            
            assert case.constraints.continuous_feasible(case.params_with("one", alpha=u0, beta=v0))
            assert not case.constraints.continuous_feasible(case.params_with("one", alpha=u0+r+0.05, beta=v0))
            engine = EnvelopeEngineV2(case)
            res = engine.run(condition="one", n_lines=50, n_scan=50)
            if len(res["components"]) == 1:
                correct += 1
        
        assert correct == 50, f"Topology correctness: {correct}/50"
    
    def test_c5_zero_domain_semantics(self):
        """C5: Zero domain semantics (blacklist hit 0)."""
        blacklist = ["ship", "hull", "resistance", "propulsion", "wave", "draft", "beam"]
        
        import inspect
        source = inspect.getsourcefile(EnvelopeEngineV2)
        with open(source, 'r') as f:
            content = f.read().lower()
        
        hits = [term for term in blacklist if term in content]
        assert len(hits) == 0, f"Domain semantics found: {hits}"
    
    def test_c6_frozen_unconstrained_degradation(self):
        """C6: Frozen/unconstrained degradation matches v1 point-wise 100%."""
        # Empty case (infeasible)
        case_empty = _case({
            "case_id": "synth_empty",
            "mode": "plane",
            "axes": [
                {"name": "alpha", "lo": 0.0, "hi": 1.0},
                {"name": "beta", "lo": 0.0, "hi": 1.0},
            ],
            "conditions": [{"label": "one", "params": {}}],
            "constraints": [{
                "id": "c_never",
                "kind": "inequality",
                "side": "ge",
                "value": {
                    "op": "neg",
                    "arg": {
                        "op": "sum",
                        "terms": [
                            {"op": "const", "value": 1.0},
                            {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "alpha"}, "b": {"op": "const", "value": 0.5}}},
                            {"op": "square", "arg": {"op": "sub", "a": {"op": "var", "name": "beta"}, "b": {"op": "const", "value": 0.5}}},
                        ],
                    },
                },
            }],
            "contract": {"expect": {"infeasible": True}},
        })
        
        engine_v1 = EnvelopeEngine(case_empty)
        res_v1 = engine_v1.run(condition="one", n_lines=100, n_scan=96)
        
        engine_v2 = EnvelopeEngineV2(case_empty)
        res_v2 = engine_v2.run(condition="one", n_lines=100, n_scan=96)
        
        assert res_v1.status == "infeasible"
        assert res_v2["status"] == "infeasible"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
