"""Use real, independently executed trials to check the comparison gates."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dashboard import check_pair, render
from run import run, write_results


def test_paired_evidence(tmp_path):
    torch.set_num_threads(1)
    args = SimpleNamespace(
        fem=Path(os.environ["TENSORFEM_SOURCE"]),
        n=2,
        device="cpu",
        seed=17,
        width=32,
        cases=8,
        group=4,
        steps=2,
        model="physics",
        save_fields=True,
    )
    rows = []
    for mode in ("03", "04"):
        args.out = tmp_path / f"pair-1-{mode}.json"
        r = run(args, mode)
        write_results(args.out, {"schema": "tensor-a100-demo/2", "records": [r]})
        rows.append(r)
    check_pair(tmp_path, *rows)
    assert render(tmp_path) == 0
    assert "Unverified" in (tmp_path / "dashboard.html").read_text()
    with pytest.raises(ValueError, match="different workloads"):
        check_pair(tmp_path, rows[0], dict(rows[1], fem_batch=1))
    args.fem_layout = "packed"
    args.out = tmp_path / "packed.json"
    packed = run(args, "04")
    with pytest.raises(ValueError, match="different workloads"):
        check_pair(tmp_path, rows[0], packed)
    path = tmp_path / rows[1]["raw_fields"]
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    arrays["displacement"][0, 4] += 1.0e-3
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="digest"):
        check_pair(tmp_path, *rows)
    assert render(tmp_path) == 0
    assert "digest" in (tmp_path / "dashboard.html").read_text()
