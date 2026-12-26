"""Optional offline fingerprint checks using real FP64 HEX8 fields."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from register_fields import register
from run import run


@pytest.mark.skipif(
    "TENSORDATA_SOURCE" not in os.environ, reason="needs pinned TensorData checkout"
)
def test_field_binding(tmp_path):
    torch.set_num_threads(1)
    root = Path(os.environ["TENSORDATA_SOURCE"])
    report = tmp_path / "fields.json"
    record = run(
        SimpleNamespace(
            fem=Path(os.environ["TENSORFEM_SOURCE"]),
            n=2,
            device="cpu",
            seed=12,
            width=32,
            cases=4,
            group=2,
            steps=2,
            save_fields=True,
            out=report,
        ),
        "03",
    )
    report.write_text(json.dumps(dict(schema="tensor-a100-demo/2", records=[record])))
    out = tmp_path / "receipt.json"
    digest = register(root, report, out)
    assert register(root, report, out, verify=True) == digest
    receipt = json.loads(out.read_text())
    assert receipt["training_binding"] == "ok"
    assert receipt["rights"]["lifecycle"] == "quarantine"
    with pytest.raises(FileExistsError):
        register(root, report, out)
    path = tmp_path / record["raw_fields"]
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    arrays["holdout_truth"][0, 4] *= 1.5
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="does not match"):
        register(root, report, out, verify=True)
    arrays["holdout_parameters"][0] = arrays["parameters"][0]
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="leakage"):
        register(root, report, out, verify=True)
