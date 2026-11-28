"""Verify both directions of heat transfer through x=3/8 of a unit periodic-y plate."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from conduction_provenance import provenance


def run_case(root, script, source, *options, package_root="src"):
    root = root.resolve()
    command = [sys.executable, script, *options]
    env = dict(os.environ, PYTHONPATH=str(root/package_root), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    output = subprocess.check_output(command, cwd=root, env=env, text=True)
    return json.loads(output), dict(driver=provenance(root/script), solver=provenance(root/source))


def directional_difference(first, second):
    return [abs(a-b) for a, b in zip(first, second, strict=True)]


def evaluate(fvm_root, sph_root, fem_root=None, dem_root=None, dg_root=None, lbm_root=None):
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
    versions = dict(physics=provenance(__file__), fvm=fvm_version, sph=sph_version)
    if fem_root is not None:
        fem, versions["fem"] = run_case(fem_root, "examples/thermal_section_reversal.py",
                                        "src/tensorfem/thermal.py")
        fem_rows = {row["n"]: row for row in fem}
    if dem_root is not None:
        dem, versions["dem"] = run_case(dem_root, "examples/thermal_section_reversal.py",
                                        "src/tensordem/thermal/contact_chain.py")
        dem_rows = {row["n"]: row for row in dem}
    if dg_root is not None:
        dg, versions["dg"] = run_case(dg_root, "benchmarks/plate_section_reversal.py",
                                      "tensordg/transient_diffusion_2d.py", package_root=".")
        versions["dg"]["face_power"] = provenance(dg_root/"tensordg/poisson_2d_bc.py")
        dg_rows = {row["n"]: row for row in dg}
    if lbm_root is not None:
        lbm, versions["lbm"] = run_case(lbm_root, "benchmarks/plate_section_reversal.py",
                                        "src/tensorlbm/thermal_common.py")
        lbm_rows = {row["n"]: row for row in lbm}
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
            row[name] = directional_difference(a, b)
        if fem_root is not None:
            fe = fem_rows[n]
            fe_heat = fe["left_right_heat_J"]
            row.update(fem_steps=fe["steps"], fem_left_right_J=fe_heat,
                       fem_error_J=directional_difference(fe_heat, reference),
                       fem_fvm_difference_J=directional_difference(fe_heat, fv_heat),
                       fem_sph_difference_J=directional_difference(fe_heat, sp_heat),
                       fem_weak_section_mismatch_J=fe["weak_section_mismatch_J"],
                       fem_reversal_s=fe["reversal_s"], fvm_reversal_s=fv["reversal_s"],
                       fem_reversal_error_s=abs(fe["reversal_s"]-reversal),
                       fvm_reversal_error_s=abs(fv["reversal_s"]-reversal))
        if dem_root is not None:
            lattice = dem_rows[n]
            particle_heat = lattice["left_right_heat_J"]
            row.update(dem_steps=lattice["steps"], dem_left_right_J=particle_heat,
                       dem_error_J=directional_difference(particle_heat, reference),
                       dem_fvm_difference_J=directional_difference(particle_heat, fv_heat),
                       dem_sph_difference_J=directional_difference(particle_heat, sp_heat),
                       dem_section_net_mismatch_J=lattice["section_net_mismatch_J"],
                       dem_left_storage_residual_J=lattice["left_storage_residual_J"])
            if fem_root is not None:
                row["dem_fem_difference_J"] = directional_difference(particle_heat, row["fem_left_right_J"])
        if dg_root is not None:
            sipg = dg_rows[n]
            dg_heat = sipg["left_right_heat_J"]
            row.update(dg_steps=sipg["steps"], dg_left_right_J=dg_heat,
                       dg_error_J=directional_difference(dg_heat, reference),
                       dg_reversal_s=sipg["reversal_s"], dg_reversal_error_s=abs(sipg["reversal_s"]-reversal),
                       dg_subdomain_balance_J=sipg["subdomain_balance_J"])
            for other in ("fvm", "sph", "fem", "dem"):
                if other in versions:
                    row[f"dg_{other}_difference_J"] = directional_difference(dg_heat, row[f"{other}_left_right_J"])
        if lbm_root is not None:
            lattice = lbm_rows[n]
            heat = lattice["left_right_heat_J"]
            row.update(lbm_steps=lattice["steps"], lbm_tau=lattice["tau"], lbm_left_right_J=heat,
                       lbm_error_J=directional_difference(heat, reference),
                       lbm_reversal_s=lattice["reversal_s"],
                       lbm_reversal_error_s=abs(lattice["reversal_s"]-reversal),
                       lbm_subdomain_balance_J=lattice["subdomain_balance_J"])
            for other in ("fvm", "sph", "fem", "dem", "dg"):
                if other in versions:
                    row[f"lbm_{other}_difference_J"] = directional_difference(heat, row[f"{other}_left_right_J"])
        comparisons.append(row)
    passed = all(row[key] < 1e-12 for row in comparisons for key in ("fvm_balance_J", "sph_balance_J"))
    for key in ("fvm_error_J", "sph_error_J"):
        passed &= max(comparisons[-1][key]) < 3e-5
        for a, b in zip(comparisons, comparisons[1:]):
            passed &= all(current < previous/3.5 for previous, current in zip(a[key], b[key]))
    passed &= max(comparisons[-1]["solver_difference_J"]) < 2e-5
    command = "python examples/fvm_sph_section_reversal.py"
    case = "periodic-y unit plate, x=3/8, t=0 to 0.012 s"
    if fem_root is not None:
        command += " --fem-root"
        case += "; Q4 uses adiabatic transverse walls for the same cosine mode"
        passed &= max(row["fem_weak_section_mismatch_J"] for row in comparisons) < 1e-12
        passed &= max(comparisons[-1]["fem_error_J"]) < 7e-5
        for key in ("fem_fvm_difference_J", "fem_sph_difference_J"):
            passed &= max(comparisons[-1][key]) < 1e-4
        for a, b in zip(comparisons, comparisons[1:]):
            passed &= all(current < previous/3.2 for previous, current in
                          zip(a["fem_error_J"], b["fem_error_J"]))
            for key in ("fem_reversal_error_s", "fvm_reversal_error_s"):
                passed &= b[key] < a[key]/3.5
    if dem_root is not None:
        command += " --dem-root"
        # Square-lattice link conductances, capacities and time steps coincide
        # with the unit-material FVM discretization in this benchmark.
        for row in comparisons:
            passed &= row["dem_steps"] == row["fvm_steps"]
            passed &= max(row["dem_fvm_difference_J"]) < 1e-12
            passed &= max(row["dem_section_net_mismatch_J"], row["dem_left_storage_residual_J"]) < 1e-12
        passed &= max(comparisons[-1]["dem_error_J"]) < 3e-5
    if dg_root is not None:
        command += " --dg-root"
        case += "; SIPG uses adiabatic transverse walls for the same cosine mode"
        passed &= max(comparisons[-1]["dg_error_J"]) < 5e-7
        passed &= comparisons[-1]["dg_reversal_error_s"] < 5e-7
        passed &= max(row["dg_subdomain_balance_J"] for row in comparisons) < 1e-12
    if lbm_root is not None:
        command += " --lbm-root"
        passed &= max(comparisons[-1]["lbm_error_J"]) < 5e-6
        passed &= comparisons[-1]["lbm_reversal_error_s"] < 2e-6
        passed &= max(row["lbm_subdomain_balance_J"] for row in comparisons) < 1e-12
    return dict(command=command, case=case, analytic_reversal_s=reversal,
                analytic_left_right_J=reference, versions=versions, runs=comparisons, passed=passed)


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--sph-root", type=Path, default=siblings/"TensorSPH")
    parser.add_argument("--fem-root", type=Path, nargs="?", const=siblings/"TensorFEM",
                        help="include the Q4 benchmark, optionally specifying its checkout")
    parser.add_argument("--dem-root", type=Path, nargs="?", const=siblings/"TensorDEM",
                        help="include the fixed particle lattice, optionally specifying its checkout")
    parser.add_argument("--dg-root", type=Path, nargs="?", const=siblings/"TensorDG",
                        help="include the quadratic SIPG benchmark, optionally specifying its checkout")
    parser.add_argument("--lbm-root", type=Path, nargs="?", const=siblings/"TensorLBM",
                        help="include D3Q7 link heat, optionally specifying its checkout")
    args = parser.parse_args()
    result = evaluate(args.fvm_root.resolve(), args.sph_root.resolve(), args.fem_root, args.dem_root, args.dg_root, args.lbm_root)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
