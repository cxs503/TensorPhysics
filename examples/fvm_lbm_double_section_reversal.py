"""Compare three signed heat intervals for the unit plate with two section reversals."""
import argparse
import json
import math
from pathlib import Path

from scipy.integrate import quad

from conduction_provenance import provenance
from fvm_sph_section_reversal import directional_difference, run_case


def reference_heat(first, second, end):
    # The third and fifth axial modes survive integration over the plate width.
    # Fit their coefficients in terms of their contributions at the first zero.
    slow, fast = 9*math.pi**2, 25*math.pi**2
    u = math.exp(-slow*(second-first))
    v = math.exp(-fast*(second-first))
    slow_weight = (1-v)/(u-v)
    fast_weight = slow_weight-1

    def power(t):
        return 1-slow_weight*math.exp(-slow*(t-first))+fast_weight*math.exp(-fast*(t-first))

    edges = (0., first, second, end)
    return [quad(power, a, b, epsabs=1e-15)[0] for a, b in zip(edges, edges[1:])]


def evaluate(fvm_root, lbm_root, sph_root=None, dem_root=None, dg_root=None, fem_root=None):
    roots = [.003, .015]
    reference = reference_heat(*roots, .025)
    versions = dict(physics=provenance(__file__))
    grids = (16, 32, 64)
    comparisons = {n: dict(n=n) for n in grids}
    passed = True
    extra = {}
    plate = "benchmarks/plate_section_reversal.py"
    paired_options = ("--double-reversal",)
    solvers = [
            ("fvm", fvm_root, "src/tensorfvm/cht/energy.py", "balance_J", plate, paired_options, grids),
            ("lbm", lbm_root, "src/tensorlbm/thermal_common.py", "subdomain_balance_J", plate, paired_options, grids)]
    if sph_root is not None:
        solvers.append(("sph", sph_root, "src/tensorsph/heat_conduction_2d.py", "subdomain_balance_J",
                        "benchmarks/case_conduction_2d/double_section_reversal.py", (), (*grids, 128)))
    if dem_root is not None:
        solvers.append(("dem", dem_root, "src/tensordem/thermal/contact_chain.py", "subdomain_balance_J",
                        "examples/thermal_section_reversal.py", paired_options, grids))
    if dg_root is not None:
        solvers.append(("dg", dg_root, "tensordg/transient_diffusion_2d.py", "subdomain_balance_J",
                        plate, paired_options, grids))
    if fem_root is not None:
        solvers.append(("fem", fem_root, "src/tensorfem/thermal.py", "subdomain_balance_J",
                        "examples/thermal_section_reversal.py", paired_options, (*grids, 128)))
    for name, root, source, balance_key, script, options, sizes in solvers:
        runs, versions[name] = run_case(root, script, source, *options,
                                        package_root="." if name == "dg" else "src")
        if name == "dg":
            versions[name]["face_power"] = provenance(root/"tensordg/poisson_2d_bc.py")
        if name == "sph":
            versions[name]["midpoint_driver"] = provenance(root/"benchmarks/case_conduction_2d/transient_wall_counterflow.py")
        if sorted(run["n"] for run in runs) != list(sizes):
            raise ValueError(f"{name} must report each comparison grid once")
        rows = []
        for run in sorted(runs, key=lambda item: item["n"]):
            times = run["reversal_times_s"]
            heats = run["signed_lobe_heat_J"]
            errors = directional_difference(heats, reference)
            timing = directional_difference(times, roots)
            passed &= (0 < times[0] < times[1] < .025 and heats[0] > 0 > heats[1] and heats[2] > 0
                       and run[balance_key] < 1e-12)
            row = dict(steps=run["steps"], reversal_times_s=times,
                signed_lobe_heat_J=heats, time_errors_s=timing, heat_errors_J=errors,
                subdomain_balance_J=run[balance_key])
            if name == "dem":
                row["lobe_sum_residual_J"] = run["lobe_sum_residual_J"]
                passed &= row["lobe_sum_residual_J"] < 1e-12
            if name == "dg":
                row["split_step_residual_J"] = run["split_step_residual_J"]
                row["storage_history_error_J"] = run["storage_history_error_J"]
                passed &= row["split_step_residual_J"] < 1e-12
            if name == "fem":
                for key in ("weak_section_mismatch_J", "split_step_residual_J"):
                    row[key] = run[key]
                    passed &= row[key] < 1e-12
                row["weak_section_history_error_J"] = run["weak_section_history_error_J"]
            rows.append(row)
            if run["n"] in comparisons:
                comparisons[run["n"]][name] = row
            else:
                extra.setdefault(name, []).append(dict(n=run["n"], **row))
        for coarse, fine in zip(rows, rows[1:]):
            for metric in ("heat_errors_J", "time_errors_s"):
                passed &= max(fine[metric]) < max(coarse[metric])/3
        passed &= max(rows[-1]["heat_errors_J"]) < 4e-5 and max(rows[-1]["time_errors_s"]) < 2e-5
    for row in comparisons.values():
        for field, delta in (("signed_lobe_heat_J", "solver_heat_differences_J"),
                             ("reversal_times_s", "solver_time_differences_s")):
            row[delta] = directional_difference(row["fvm"][field], row["lbm"][field])
            for i, (name, *_) in enumerate(solvers[2:], start=2):
                for other, *_ in solvers[:i]:
                    row[f"{name}_{other}_{delta}"] = directional_difference(row[name][field], row[other][field])
        if dem_root is not None:
            passed &= row["dem"]["steps"] == row["fvm"]["steps"]
            passed &= max(row["dem_fvm_solver_heat_differences_J"]) < 1e-12
            passed &= max(row["dem_fvm_solver_time_differences_s"]) < 1e-12
    command = "python examples/fvm_lbm_double_section_reversal.py"
    if sph_root is not None:
        command += " --sph-root"
    if dem_root is not None:
        command += " --dem-root"
    if dg_root is not None:
        command += " --dg-root"
    if fem_root is not None:
        command += " --fem-root"
    return dict(command=command, **({"additional_refinement": extra} if extra else {}),
                section_x_m=3/8, end_s=.025, reference_reversal_times_s=roots,
                reference_signed_lobe_heat_J=reference, versions=versions,
                runs=list(comparisons.values()), passed=passed)


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--lbm-root", type=Path, default=siblings/"TensorLBM")
    parser.add_argument("--sph-root", type=Path, nargs="?", const=siblings/"TensorSPH",
                        help="include the SPH fixed-temperature benchmark and its finer grid")
    parser.add_argument("--dem-root", type=Path, nargs="?", const=siblings/"TensorDEM",
                        help="include signed heat from the fixed particle network")
    parser.add_argument("--dg-root", type=Path, nargs="?", const=siblings/"TensorDG",
                        help="include the quadratic SIPG benchmark")
    parser.add_argument("--fem-root", type=Path, nargs="?", const=siblings/"TensorFEM",
                        help="include Q4 directional heat and both weak-form traces")
    args = parser.parse_args()
    result = evaluate(args.fvm_root, args.lbm_root, args.sph_root, args.dem_root, args.dg_root, args.fem_root)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
