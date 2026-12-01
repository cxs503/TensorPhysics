"""Compare transient solvers with diffusion into a slab ending at an insulated contact."""
import argparse
import json
from itertools import combinations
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


def dem_wall_step(dem, k, dx, grid, driven):
    # Unit cross section, centre particles and two pinned reservoir nodes.
    n = len(k)
    links, capacities = dem.cell_centered_slab_network(np.full(n, dx), k, k)
    links[n//2] = np.inf
    initial = np.zeros((n+2, 1))
    initial[0 if driven == "west" else -1, 0] = 1.
    history, heat = dem.transient_lattice_temperatures(
        (links[:, None], 1.), capacities[:, None], grid, initial, return_link_heat=True)
    axial_heat = heat["x"][:, :, 0]
    np.testing.assert_array_equal(axial_heat[:, n//2], 0.)
    return history[:, 1:-1, 0], axial_heat


def lbm_wall_step(lbm, k, dx, times, driven):
    import torch

    n = len(k)
    # Diffusive refinement keeps the lattice relaxation time fixed across grids.
    dt = .16*dx**2
    sample_steps = np.rint(times/dt).astype(int)
    np.testing.assert_allclose(sample_steps*dt, times, rtol=1e-14, atol=0.)
    # Conductivity equals volumetric capacity in each material (alpha=1 m²/s).
    tau = .5 + 4*dt/dx**2
    capacity = torch.from_numpy(k)
    units = dict(dt=dt, spacing=dx, volumetric_heat_capacity=(float(k[0]), float(k[-1])))
    walls = (float(driven == "west"), float(driven == "east"))
    zero = torch.zeros((1, 1, n), dtype=torch.float64)
    g = lbm.thermal_equilibrium_3d(zero, zero, zero, zero)
    fields = np.zeros((sample_steps[-1]+1, n))
    heats = np.empty((sample_steps[-1], n+1))
    for i in range(sample_steps[-1]):
        post = lbm.thermal_collide_bgk_3d(g, lbm.thermal_macroscopic_3d(g), zero, zero, zero, tau)
        g, _ = lbm.thermal_contact_plane_3d(lbm.thermal_stream_3d(post), "x", n//2, np.inf, **units)
        g, (west, east) = lbm.thermal_temperature_wall_pair_3d(g, "x", walls, **units)
        axial, _, _ = lbm.thermal_link_fluxes_3d(post, streamed=g, dt=dt, spacing=dx,
                                                 volumetric_heat_capacity=capacity)
        fields[i+1] = lbm.thermal_macroscopic_3d(g).flatten().numpy()
        heats[i, 1:-1] = dt*axial.flatten().numpy()
        heats[i, 0], heats[i, -1] = dt*west.item(), -dt*east.item()
    np.testing.assert_array_equal(heats[:, n//2], 0.)
    return fields, heats, sample_steps[1:]


def measure(energy, sph, n, driven, dem=None, lbm=None):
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
    sections = {}
    samples = [
        ("fvm", fv[:, 0], fv_heat, idx, mean),
        ("sph", sp.numpy(), sp_heat.numpy(), np.arange(1, len(times)), point),
    ]
    if dem is not None:
        particles, particle_heat = dem_wall_step(dem, k, dx, grid, driven)
        samples.append(("dem", particles, particle_heat, idx, point))
    if lbm is not None:
        lattice_field, lattice_heat, lattice_idx = lbm_wall_step(lbm, k, dx, times, driven)
        samples.append(("lbm", lattice_field, lattice_heat, lattice_idx, point))
    for name, field, heat, indices, exact in samples:
        residual = np.max(abs(dx*k*np.diff(field, axis=0)+np.diff(heat, axis=1)))
        u = field[indices]
        q = heat.cumsum(axis=0)[indices-1]
        if driven == "east":
            u, q = u[:, ::-1], -q[:, ::-1]
        leakage = np.max(abs(q[:, mid:]))
        np.testing.assert_allclose(u[:, mid:], 0., rtol=0., atol=1e-13)
        np.testing.assert_allclose([residual, leakage], 0., rtol=0., atol=1e-12)
        q = q[:, :mid+1]
        sections[name] = q
        results[name] = dict(field_error_K=float(np.max(abs(u[:, :mid]-exact))),
                             section_heat_error_J_m2=float(np.max(abs(q-exact_heat))),
                             wall_heat_J_m2=q[:, 0].tolist(),
                             max_cell_balance_J_m2=float(residual), max_isolated_heat_J_m2=float(leakage))
    differences = {f"{a}_{b}": float(np.max(abs(sections[a]-sections[b])))
                   for a, b in combinations(sections, 2)}
    row = dict(n=n, driven_wall=driven, solvers=results, sample_times_s=times[1:].tolist(),
                reference_wall_heat_J_m2=exact_heat[:, 0].tolist(),
                max_cross_solver_section_difference_J_m2=max(differences.values()))
    if dem is not None or lbm is not None:
        row["pairwise_section_difference_J_m2"] = differences
    return row


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--sph-root", type=Path, default=siblings/"TensorSPH")
    parser.add_argument("--dem-root", type=Path, nargs="?", const=siblings/"TensorDEM",
                        help="also integrate the fixed-particle thermal network")
    parser.add_argument("--lbm-root", type=Path, nargs="?", const=siblings/"TensorLBM",
                        help="also stream the D3Q7 thermal lattice and integrate its link fluxes")
    args = parser.parse_args()
    sys.path[:0] = [str(root.resolve()/"src") for root in (args.fvm_root, args.sph_root, args.dem_root, args.lbm_root) if root is not None]
    from tensorfvm.cht import energy
    from tensorsph import heat_conduction_2d as sph

    versions = dict(physics=provenance(__file__), fvm=provenance(energy.__file__), sph=provenance(sph.__file__))
    command = "python examples/fvm_sph_insulated_wall_step.py"
    dem = None
    if args.dem_root is not None:
        from tensordem.thermal import contact_chain as dem
        versions["dem"] = provenance(dem.__file__)
        command += " --dem-root"

    lbm = None
    if args.lbm_root is not None:
        from tensorlbm import thermal_common as lbm
        versions["lbm"] = provenance(lbm.__file__)
        command += " --lbm-root"

    runs = []
    for driven in ("west", "east"):
        previous = None
        for n in (16, 32, 64):
            row = measure(energy, sph, n, driven, dem, lbm)
            if previous:
                assert previous["max_cross_solver_section_difference_J_m2"] > 3*row["max_cross_solver_section_difference_J_m2"]
                for solver in row["solvers"]:
                    for metric in ("field_error_K", "section_heat_error_J_m2"):
                        assert previous["solvers"][solver][metric] > 3*row["solvers"][solver][metric]
            previous = row
            runs.append(row)
    print(json.dumps(dict(command=command, runs=runs, versions=versions,
        passed=True), indent=2, allow_nan=False))
