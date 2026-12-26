"""CPU unit tests for the explicit 40GB explore acceptance gate.

Covers both paths: the unchanged strict-80g gate (rejects 40GB) and the
opt-in explore-40g gate (accepts a 40GB A100, rejects smaller boards),
plus the record/dashboard bookkeeping that keeps the two modes apart.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from acceptance import EXPLORE, STRICT, check, resolve
from dashboard import check_pair, render
from run import run, write_results

SXM80 = "NVIDIA A100-SXM4-80GB"
PCIE40 = "NVIDIA A100-PCIE-40GB"
GiB = 1024**3


def test_resolve_default_env_and_cli(monkeypatch):
    monkeypatch.delenv("A100_ACCEPTANCE", raising=False)
    assert resolve() == STRICT
    monkeypatch.setenv("A100_ACCEPTANCE", EXPLORE)
    assert resolve() == EXPLORE
    assert resolve(STRICT) == STRICT  # CLI wins over environment
    with pytest.raises(ValueError):
        resolve("explore-80g")
    with pytest.raises(ValueError):
        check("explore-80g", SXM80, 80 * GiB, 1)


@pytest.mark.parametrize(
    "mode,name,total,count,ok",
    [
        (STRICT, SXM80, 80 * GiB, 1, True),
        (STRICT, SXM80, 75 * GiB, 1, True),
        (STRICT, PCIE40, 40 * GiB, 1, False),  # 40GB must stay rejected by default
        (STRICT, SXM80, 74 * GiB, 1, False),
        (STRICT, "NVIDIA H100-SXM", 80 * GiB, 1, False),
        (STRICT, SXM80, 80 * GiB, 2, False),
        (EXPLORE, PCIE40, 40 * GiB, 1, True),
        (EXPLORE, SXM80, 80 * GiB, 1, True),
        (EXPLORE, PCIE40, 16 * GiB, 1, True),
        (EXPLORE, PCIE40, 15 * GiB, 1, False),
        (EXPLORE, "NVIDIA H100-PCIE", 40 * GiB, 1, False),
        (EXPLORE, PCIE40, 40 * GiB, 2, False),
    ],
)
def test_gate_paths(mode, name, total, count, ok):
    if ok:
        assert check(mode, name, total, count) == total
    else:
        with pytest.raises(RuntimeError):
            check(mode, name, total, count)


def _args(tmp_path, mode, out_name, **kw):
    base = dict(
        fem=Path(os.environ["TENSORFEM_SOURCE"]),
        n=2,
        device="cpu",
        seed=7,
        width=32,
        cases=8,
        group=2,
        steps=2,
        model="physics",
        acceptance=mode,
        out=tmp_path / out_name,
        save_fields=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_record_carries_acceptance_mode_and_measured_memory(tmp_path):
    r = run(_args(tmp_path, EXPLORE, "m01.json"), "01")
    assert r["acceptance_mode"] == EXPLORE
    assert r["gpu_total_memory_bytes"] is None  # CPU: nothing measured
    r = run(_args(tmp_path, STRICT, "m02.json"), "01")
    assert r["acceptance_mode"] == STRICT
    write_results(_args(tmp_path, STRICT, "m02.json").out,
                  {"schema": "tensor-a100-demo/2", "records": [r]})


def test_dashboard_rejects_cross_mode_pairs(tmp_path):
    torch.set_num_threads(1)
    rows = []
    for mode in ("03", "04"):
        args = _args(tmp_path, EXPLORE, f"pair-1-{mode}.json", save_fields=True)
        r = run(args, mode)
        write_results(args.out, {"schema": "tensor-a100-demo/2", "records": [r]})
        rows.append(r)
    check_pair(tmp_path, *rows)  # same mode: accepted
    with pytest.raises(ValueError, match="different workloads"):
        check_pair(tmp_path, rows[0], dict(rows[1], acceptance_mode=STRICT))
    # Old records without the field still pair with each other (run-1 evidence).
    legacy_a = {k: v for k, v in rows[0].items() if k != "acceptance_mode"}
    legacy_b = {k: v for k, v in rows[1].items() if k != "acceptance_mode"}
    check_pair(tmp_path, legacy_a, legacy_b)


def test_dashboard_labels_explore_pairs(tmp_path):
    torch.set_num_threads(1)
    for mode in ("03", "04"):
        args = _args(tmp_path, EXPLORE, f"pair-2-{mode}.json", save_fields=True)
        r = run(args, mode)
        # Present the CPU-computed fields under the 40GB board identity so the
        # render path can be exercised; physical fields stay the real ones.
        r = dict(r, hardware=PCIE40, device="cuda:0")
        write_results(args.out, {"schema": "tensor-a100-demo/2", "records": [r]})
    assert render(tmp_path) == 1
    page = (tmp_path / "dashboard.html").read_text()
    assert "探索模式" in page
    assert "不构成 80GB 验收" in page
    # A strict-mode pair on the same 40GB board must NOT be verified.
    for mode in ("03", "04"):
        args = _args(tmp_path, STRICT, f"pair-3-{mode}.json", save_fields=True)
        r = run(args, mode)
        r = dict(r, hardware=PCIE40, device="cuda:0")
        write_results(args.out, {"schema": "tensor-a100-demo/2", "records": [r]})
    assert render(tmp_path) == 1  # only the explore pair counts
    page = (tmp_path / "dashboard.html").read_text()
    assert "Unverified" not in page.split("Serial ÷ parallel")[1].split("</article>")[0]
