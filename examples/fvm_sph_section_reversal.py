"""Verify both directions of heat transfer through x=3/8 of a unit periodic-y plate."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from conduction_provenance import provenance


def run_case(root, script, source, *options):
    command = [sys.executable, script, *options]
    env = dict(os.environ, PYTHONPATH=str(root/"src"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    output = subprocess.check_output(command, cwd=root, env=env, text=True)
    return json.loads(output), dict(driver=provenance(root/script), solver=provenance(root/source))


def evaluate(fvm_root, sph_root):
    fvm, fvm_version = run_case(fvm_root, "benchmarks/plate_section_reversal.py",
                                "src/tensorfvm/cht/energy.py")
    sph, sph_version = run_case(sph_root, "benchmarks/case_conduction_2d/transient_wall_counterflow.py",
                                "src/tensorsph/heat_conduction_2d.py", "--section-budget")
    # Spatial integration leaves P(t)=1-A exp(-rate*t). Split at its unique zero.
    rate = 25*math.pi**2
    amplitude = .75*math.pi*math.cos(15*math.pi/8)
    reversal = math.log(amplitude)/rate
    def primitive(t):
        return t + amplitude*math.expm1(-rate*t)/rate
    reference = [-primitive(reversal), primitive(.012)-primitive(reversal)]
    sph_rows = {row["n"]: row for row in sph}
    fvm_rows = {row["n"]: row for row in fvm}
    comparisons = []
    for n in (16, 32, 64):
        fv, sp = fvm_rows[n], sph_rows[n]
        fv_heat = fv["left_right_heat_J"]
        sp_heat = sp["section_right_left_J"][::-1]
        row = dict(n=n, fvm_steps=fv["steps"], sph_steps=sp["steps"],
                   fvm_left_right_J=fv_heat, sph_left_right_J=sp_heat,
                   fvm_balance_J=fv["balance_J"], sph_balance_J=sp["subdomain_balance_J"])
        for name, a, b in (("fvm_error_J", fv_heat, reference), ("sph_error_J", sp_heat, reference),
                           ("solver_difference_J", fv_heat, sp_heat)):
            row[name] = [abs(x-y) for x, y in zip(a, b, strict=True)]
        comparisons.append(row)
    passed = all(row[key] < 1e-12 for row in comparisons for key in ("fvm_balance_J", "sph_balance_J"))
    for key in ("fvm_error_J", "sph_error_J"):
        passed &= max(comparisons[-1][key]) < 3e-5
        for a, b in zip(comparisons, comparisons[1:]):
            passed &= all(current < previous/3.5 for previous, current in zip(a[key], b[key]))
    passed &= max(comparisons[-1]["solver_difference_J"]) < 2e-5
    return dict(command="python examples/fvm_sph_section_reversal.py", case="periodic-y unit plate, x=3/8, t=0 to 0.012 s", analytic_reversal_s=reversal,
                analytic_left_right_J=reference, versions=dict(physics=provenance(__file__),
                fvm=fvm_version, sph=sph_version), runs=comparisons, passed=passed)


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--sph-root", type=Path, default=siblings/"TensorSPH")
    args = parser.parse_args()
    result = evaluate(args.fvm_root.resolve(), args.sph_root.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
