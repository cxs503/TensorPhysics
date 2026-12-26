"""Real SUBOFF primal, adjoint, finite differences and capability checks."""

import json

import pytest
import torch
from suboff09 import benchmark


def test_suboff09_discrete_gradient():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = benchmark(L=6, steps=2, repeats=2)
    finally:
        torch.set_num_threads(previous)
    assert result["passed"] and result["device"] == "cpu"
    assert result["gpu"] is None
    assert len(result["finite_differences"]) == 2
    assert list(result["pairs"][0]) == ["float64", "float32"]
    assert list(result["pairs"][1]) == ["float32", "float64"]
    assert "paired_median_fp64_over_mode" not in result["summary"]["float32"]
    for rows in result["pairs"]:
        ref = rows["float64"]
        mixed = rows["float32"]
        assert mixed["cd"] == ref["cd"] > 0
        assert ref["gradient"] < 0
        assert 0 < mixed["vs_fp64"] < 1e-5
        for p in result["finite_differences"]:
            estimate = (p["cd_plus"] - p["cd_minus"]) / (2 * p["h"])
            assert mixed["gradient"] == pytest.approx(estimate, rel=1e-5)
        assert ref["total_s"] > 0 and mixed["peak_allocated_bytes"] is None
    json.dumps(result, allow_nan=False)


def test_suboff09_no_silent_precision_fallback():
    with pytest.raises(RuntimeError, match="BF16"):
        benchmark(modes="float64,bfloat16")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="device unavailable"):
            benchmark(device="cuda")
    for modes in ("float32", "float64,float64", "float64,float16", "float32,float64"):
        with pytest.raises(ValueError):
            benchmark(modes=modes)
    with pytest.raises(ValueError):
        benchmark(repeats=0)


def test_checkpoint_replay_matches_uncheckpointed_primal_and_adjoint():
    from dataclasses import replace

    from suboff09 import evaluate, lbm

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        cfg = lbm.SuboffAdConfig(
            L=6,
            n_steps=2,
            device="cpu",
            dtype="float64",
            backward_precision="float32",
            checkpoint=False,
        )
        a = evaluate(cfg)
        b = evaluate(replace(cfg, checkpoint=True))
        assert b["cd"] == a["cd"]
        assert b["gradient"] == pytest.approx(a["gradient"], rel=1e-12)
    finally:
        torch.set_num_threads(previous)
