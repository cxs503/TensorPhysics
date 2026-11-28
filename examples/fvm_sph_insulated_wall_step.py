"""Compare two transient solvers with diffusion into a slab ending at an insulated contact."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from conduction_provenance import provenance


def reference(n, sample_times):
    # Origin at the driven wall. The open contact fixes zero flux at x=L.
    length, dx = .5, 1/n
    wave = (np.arange(64)+.5)*np.pi/length
    decay = np.exp(-sample_times[:, None]*wave**2)
    cuts = np.arange(n//2+1)*dx
    modes = np.sin(wave[:, None]*(cuts[:-1]+.5*dx))
    amplitude = (2/length)*decay/wave
    point = 1-amplitude @ modes
    mean = 1-(amplitude*np.sinc(wave*dx/(2*np.pi))) @ modes
    # Heat crossing x equals the energy accumulated between x and L.
    heat = length-cuts-(amplitude/wave) @ np.cos(wave[:, None]*cuts)
    return point, mean, heat


def measure(energy, sph, n, driven):
    dx, mid = 1/n, n//2
    times = np.array([0., .01, .04, .12])
    steps = 12*n
    grid = np.linspace(0., times[-1], steps+1)
    idx = np.rint(times[1:]*steps/times[-1]).astype(int)
    k = np.repeat([1., 3.], mid)
    if driven == "east":
        k = k[::-1].copy()
    contact = np.zeros(n-1)
    contact[mid-1] = np.inf
    bc = {s: dict(type="dirichlet", values=float(s == driven)) for s in ("west", "east")}
    fv, ledger = energy.solve_transient_conduction(np.full(n, dx), [1.], k, k, bc, grid, 0.,
        contact_resistance_x=contact[None, :], rannacher=True, return_face_heat=True)
    wall = ledger["wall"]
    fv_heat = np.column_stack((wall["west"], ledger["interior"]["x"][:, 0], -wall["east"]))
    sp, sp_heat = sph.solve_transient_layered_slab(np.zeros(n), times, dx,
        (bc["west"]["values"], bc["east"]["values"]), conductivity=k, volumetric_heat_capacity=k,
        contact_resistance_x=contact, method="exponential", return_x_heat=True)
    point, mean, exact_heat = reference(n, times[1:])
    results = {}
    sections = []
    for name, field, heat, indices, exact in (
        ("fvm", fv[:, 0], fv_heat, idx, mean),
        ("sph", sp.numpy(), sp_heat.numpy(), np.arange(1, len(times)), point),
    ):
        residual = np.max(abs(dx*k*np.diff(field, axis=0)+np.diff(heat, axis=1)))
        u = field[indices]
        q = heat.cumsum(axis=0)[indices-1]
        if driven == "east":
            u, q = u[:, ::-1], -q[:, ::-1]
        leakage = np.max(abs(q[:, mid:]))
        np.testing.assert_allclose(u[:, mid:], 0., rtol=0., atol=1e-13)
        np.testing.assert_allclose([residual, leakage], 0., rtol=0., atol=1e-12)
        q = q[:, :mid+1]
        sections.append(q)
        results[name] = dict(field_error_K=float(np.max(abs(u[:, :mid]-exact))),
                             section_heat_error_J_m2=float(np.max(abs(q-exact_heat))),
                             wall_heat_J_m2=q[:, 0].tolist(),
                             max_cell_balance_J_m2=float(residual), max_isolated_heat_J_m2=float(leakage))
    return dict(n=n, driven_wall=driven, solvers=results, sample_times_s=times[1:].tolist(),
                reference_wall_heat_J_m2=exact_heat[:, 0].tolist(),
                max_cross_solver_section_difference_J_m2=float(np.max(abs(sections[0]-sections[1]))))


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--sph-root", type=Path, default=siblings/"TensorSPH")
    args = parser.parse_args()
    sys.path[:0] = [str(root.resolve()/"src") for root in (args.fvm_root, args.sph_root)]
    from tensorfvm.cht import energy
    from tensorsph import heat_conduction_2d as sph

    runs = []
    for driven in ("west", "east"):
        previous = None
        for n in (16, 32, 64):
            row = measure(energy, sph, n, driven)
            if previous:
                assert previous["max_cross_solver_section_difference_J_m2"] > 3*row["max_cross_solver_section_difference_J_m2"]
                for solver in ("fvm", "sph"):
                    for metric in ("field_error_K", "section_heat_error_J_m2"):
                        assert previous["solvers"][solver][metric] > 3*row["solvers"][solver][metric]
            previous = row
            runs.append(row)
    print(json.dumps(dict(command="python examples/fvm_sph_insulated_wall_step.py", runs=runs,
        versions=dict(physics=provenance(__file__), fvm=provenance(energy.__file__), sph=provenance(sph.__file__)),
        passed=True), indent=2, allow_nan=False))
