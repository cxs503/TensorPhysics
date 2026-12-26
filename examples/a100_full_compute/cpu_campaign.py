"""Reproduce a frozen comparison with 32 holdouts and two grid sizes."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch
from register_fields import register
from run import run, tune, write_results


def report(args, out):
    summary = {
        "schema": "tensorphysics.a100.cpu-verification/1",
        "seed": args.seed,
        "cases": args.cases,
        "holdout": args.holdout,
        "steps": args.steps,
        "group": args.group,
        "width": args.width,
        "model": args.model,
        "device": "cpu",
        "runs": [],
    }
    for n in (4, 8):
        args.n = n
        reference = None
        for mode in ("03", "04", "06"):
            fields = {}
            args.out = out / f"mesh-{n}-{mode}.json"
            r = run(args, mode, collect=fields)
            write_results(args.out, dict(schema="tensor-a100-demo/2", records=[r]))
            if reference is None:
                reference = fields
            if not torch.equal(reference["parameters"], fields["parameters"]):
                raise RuntimeError("case mismatch")
            x = reference["displacement"]
            delta = float(
                ((fields["displacement"] - x).norm(dim=1) / x.norm(dim=1)).max()
            )
            if not np.isfinite(delta) or delta > 1e-7:
                raise RuntimeError("inconsistent physical labels across schedules")
            if mode == "03":
                losses = r["losses"]
            if mode == "04":
                np.testing.assert_allclose(losses, r["losses"], rtol=1e-6, atol=1e-10)
            if r["train_steps"] != 256 or r["timed_solves"] != 64:
                raise RuntimeError("mismatched work")
            if os.getenv("TENSORDATA_SOURCE"):
                params = (
                    Path(os.environ["TENSORDATA_SOURCE"]),
                    args.out,
                    args.out.with_suffix(".binding.json"),
                )
                register(*params)
                register(*params, verify=True)
            summary["runs"].append(
                dict(
                    mode=mode,
                    n=n,
                    dofs=r["dofs"],
                    fem_pin=r["fem_pin"],
                    torch=r["torch"],
                    field_digest=r["data_sha256"],
                    max_field_delta_vs_03=delta,
                    max_true_residual=r["max_relative_residual"],
                    train_updates=r["train_steps"],
                    timed_case_iterations=r["iterations"],
                    holdout_seed=r["holdout_seed"],
                    raw_median=median(r["holdout_relative_l2"]),
                    raw_max=max(r["holdout_relative_l2"]),
                    corrected_max=max(r["holdout_corrected_error"]),
                    cold_steps=sum(r["holdout_cold_iterations"]),
                    hybrid_steps=sum(r["holdout_warm_iterations"]),
                    snapshot_steps=sum(r["snapshot_only"]["iterations"]),
                    snapshot_max=max(r["snapshot_only"]["relative_l2"]),
                    snapshot_corrected_max=max(r["snapshot_only"]["corrected_error"]),
                    per_case={
                        name: r[name]
                        for name in (
                            "holdout_cold_iterations",
                            "holdout_warm_iterations",
                        )
                    },
                    snapshot_iterations=r["snapshot_only"]["iterations"],
                )
            )
    args.n = 4
    args.cases = 32
    args.holdout = 4
    args.steps = 4
    args.tune_repeats = 3
    records, selection = tune(args)
    write_results(
        out / "calibration.json",
        dict(schema="tensor-a100-demo/2", records=records, tuning=selection),
    )
    summary["calibration"] = dict(
        selection,
        cases=args.cases,
        holdout=args.holdout,
        steps=args.steps,
        mesh=args.n,
        max_field_difference=max(r.get("max_field_difference", 0) for r in records),
        timings=[
            dict(batch=r["fem_batch"], layout=r["fem_layout"], seconds=r["elapsed_s"])
            for r in records[1:]
        ],
    )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    out = cli.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    args = SimpleNamespace(
        fem=Path(os.environ["TENSORFEM_SOURCE"]),
        device="cpu",
        seed=86327,
        width=64,
        cases=64,
        group=8,
        steps=32,
        holdout=32,
        model="physics",
        save_fields=True,
        check_every=8,
    )
    summary = report(args, out)
    write_results(out / "cpu-verification.json", summary)
    print(
        json.dumps(
            [
                {
                    k: r[k]
                    for k in (
                        "mode",
                        "dofs",
                        "cold_steps",
                        "hybrid_steps",
                        "snapshot_steps",
                        "corrected_max",
                    )
                }
                for r in summary["runs"]
            ]
        )
    )
