"""Verify signed steady contact jumps in a three-layer slab at a 300 K datum."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from conduction_provenance import provenance


def dem_contact_jumps(dem, k, r, dx, ny, west, east):
    # Each row has unit depth and cross-sectional area dx. Reservoir links
    # terminate at the walls; internal links join adjacent particle centres.
    blocked = np.isposinf(r)
    finite_r = np.where(blocked, 0., r)
    links, _ = dem.cell_centered_slab_network(np.full(len(k), dx), k, 1.,
                                              area=dx, contact_resistance=finite_r)
    links[1:-1] = np.where(blocked, np.inf, links[1:-1])
    rx = np.broadcast_to(links[:, None], (len(k)+1, ny))
    ry = np.broadcast_to((1/np.pad(k, (1, 1), mode="edge"))[:, None], (len(k)+2, ny))
    field = dem.lattice_network_temperatures(len(k)+2, ny, (rx, ry), west, east, periodic_y=True)
    center = field[1:-1].T
    power = -np.diff(center, axis=1)/links[1:-1]
    jump = dem.slab_contact_temperature_jumps(power, finite_r, area=dx)
    half = .5/k  # half-cell K/W for square cells of unit depth
    left = center[:, :-1]-power*half[:-1]
    right = center[:, 1:]+power*half[1:]
    subtraction = left-right
    return np.where(blocked, subtraction, jump), subtraction, power/dx


def lbm_contact_jumps(lbm, k, dx, ny, west, east, faces, resistances):
    # Build the row-uniform steady fixed point of the public D3Q7 timestep.
    # Unit-capacity materials and the same fixed walls are used by all solvers.
    n = len(k)
    dt = dx**2/16
    tau = .5 + 4*torch.from_numpy(k)*dt/dx**2
    units = dict(dt=dt, spacing=dx)

    def step(g, walls):
        zero = torch.zeros_like(g[0])
        post = lbm.thermal_collide_bgk_3d(g, lbm.thermal_macroscopic_3d(g), zero, zero, zero, tau)
        streamed = lbm.thermal_stream_3d(post)
        fluxes, jumps = [], []
        for face, resistance in zip(faces, resistances):
            streamed, flux, jump = lbm.thermal_contact_plane_3d(
                streamed, "x", int(face), resistance, return_temperature_jump=True, **units)
            fluxes.append(flux[0])
            jumps.append(jump[0])
        updated, _ = lbm.thermal_temperature_wall_pair_3d(streamed, "x", walls, **units)
        return updated, torch.stack(fluxes, dim=1), torch.stack(jumps, dim=1)

    # With homogeneous walls the timestep is linear. Apply it to the basis
    # to assemble I-S, then solve with the wall contribution as the RHS.
    basis = torch.eye(7*n, dtype=torch.float64)
    matrix = torch.stack([v - step(v.reshape(7, 1, 1, n), (0., 0.))[0].ravel() for v in basis], dim=1)
    rhs = step(torch.zeros((7, 1, 1, n), dtype=torch.float64), (west-east, 0.))[0]
    relative = torch.linalg.solve(matrix, rhs.ravel()).reshape_as(rhs)
    datum = torch.full_like(rhs[0], east)
    zero = torch.zeros_like(datum)
    g = (relative + lbm.thermal_equilibrium_3d(datum, zero, zero, zero)).expand(-1, 1, ny, -1)
    updated, flux, jump = step(g, (west, east))
    torch.testing.assert_close(updated, g, rtol=0, atol=1e-12)
    center = lbm.thermal_macroscopic_3d(g)[0].numpy()
    flux = flux.numpy()
    left = center[:, faces-1] - flux*(.5*dx/k[faces-1])
    right = center[:, faces] + flux*(.5*dx/k[faces])
    return jump.numpy(), left-right, flux


def fem_insulated_contacts(fem, k, dx, west, east, faces, resistances):
    # The transversely uniform solution reduces to a unit-area LINE2 rod.
    # Duplicate each material boundary so the two traces have independent DOFs.
    n = len(k)
    coordinates = np.insert(np.arange(n+1)*dx, faces, faces*dx)
    left = np.arange(n) + np.searchsorted(faces, np.arange(n), side="right")
    elements = np.column_stack((left, left+1))
    pairs = np.column_stack((left[faces-1]+1, left[faces]))
    model = fem.ThermalModel(
        torch.from_numpy(coordinates[:, None]), torch.from_numpy(elements), torch.from_numpy(k), 1., 1.,
        torch.tensor([0, len(coordinates)-1]), torch.tensor([west, east], dtype=torch.float64),
        contact_pairs=torch.from_numpy(pairs), contact_conductance=torch.from_numpy(1/np.asarray(resistances)))
    temperature = fem.solve_steady_thermal(model, sparse=True)
    flux = fem.thermal_contact_pair_power(model, temperature).numpy()
    jump = temperature[pairs[:, 0]]-temperature[pairs[:, 1]]
    open_face = faces[np.isposinf(resistances)].item()
    exact_field = np.where(np.arange(n) < open_face, west, east)
    field_error = np.max(abs(temperature.numpy()[elements]-exact_field[:, None]))
    np.testing.assert_allclose(field_error, 0., atol=2e-11)
    return jump.numpy(), flux, float(field_error)


def measure(energy, sph, n, resistances, direction, *, dem=None, lbm=None, fem=None):
    # The first and last materials occupy a quarter metre; the middle occupies half.
    dx, ny = 1/n, 4
    k = np.repeat([2., .5, 4.], [n//4, n//2, n//4])
    contact_indices = np.array([n//4-1, 3*n//4-1])
    r = np.zeros(n-1)
    r[contact_indices] = resistances
    west, east = 300.+direction, 300.
    expected_flux = direction/(.25/2 + .5/.5 + .25/4 + sum(resistances))
    blocked = np.isposinf(r)
    insulated = blocked.any()
    # Each disconnected portion is isothermal at its own prescribed wall.
    all_jumps = np.where(blocked, direction, 0.) if insulated else expected_flux*r
    expected = all_jumps[contact_indices]
    atol = 2e-11 if insulated else 0.

    widths, heights = np.full(n, dx), np.full(ny, dx)
    contact = np.tile(r, (ny, 1))
    bc = dict(west=dict(type="dirichlet", values=west), east=dict(type="dirichlet", values=east))
    _, info = energy.solve_steady_energy(widths, heights, np.tile(k, (ny, 1)),
        np.zeros((ny, n+1)), np.zeros((ny+1, n)), bc, contact_resistance_x=contact,
        return_interior_power=True, return_interior_traces=True)
    trace_options = dict(interior_traces=info["interior_traces"]) if insulated else {}
    fv = energy.interior_contact_temperature_jumps(widths, heights, info["interior_power"],
                                                  contact_resistance_x=contact, **trace_options)["x"]
    fv_left, fv_right = info["interior_traces"]["x"]

    temperature, flux = sph.solve_harmonic_layered_slab(
        torch.zeros((ny, n), dtype=torch.float64), dx, (west, east), 0.,
        conductivity=k, volumetric_heat_capacity=1., contact_resistance_x=r, return_x_flux="by_row")
    sp_left, sp_right = sph.layered_slab_contact_temperatures(temperature, flux, dx, k)
    trace_options = dict(contact_temperatures=(sp_left, sp_right)) if insulated else {}
    sp = sph.layered_slab_contact_jumps(flux, r, **trace_options).numpy()
    # Real driving data at zero frequency must give real jumps on every row.
    np.testing.assert_array_equal(sp.imag, 0.)

    results = {}
    samples = [("fvm", fv, fv_left-fv_right), ("sph", sp.real, (sp_left-sp_right).real.numpy())]
    fluxes = dict(fvm=info["interior_power"]["x"]/dx, sph=flux.numpy()[:, 1:-1])
    if dem is not None:
        particle, subtraction, fluxes["dem"] = dem_contact_jumps(dem, k, r, dx, ny, west, east)
        samples.append(("dem", particle, subtraction))
    for name, values, subtraction in samples:
        error = np.max(abs(values[:, contact_indices]-expected), axis=0)
        np.testing.assert_allclose(values, np.broadcast_to(all_jumps, values.shape), rtol=2e-10, atol=atol)
        results[name] = dict(first_row_jump_K=values[0, contact_indices].tolist(),
                             max_row_error_K=error.tolist(),
                             subtracted_first_row_K=subtraction[0, contact_indices].tolist())
        if insulated:
            face_flux = fluxes[name][:, contact_indices]
            np.testing.assert_array_equal(fluxes[name][:, blocked], 0.)
            np.testing.assert_allclose(face_flux, 0., rtol=0., atol=atol)
            results[name]["max_flux_error_W_m2"] = float(np.max(abs(face_flux)))
    difference = np.max(abs(fv[:, contact_indices]-sp.real[:, contact_indices]), axis=0)
    row = dict(n=n, rows=ny, west_K=west, east_K=east, resistance_m2_K_W=["infinity" if np.isinf(v) else v for v in resistances],
                reference_jump_K=expected.tolist(), solvers=results, max_solver_difference_K=difference.tolist())
    if dem is not None:
        for name, values, _ in samples[:2]:
            delta = np.max(abs(particle[:, contact_indices]-values[:, contact_indices]), axis=0)
            row[f"dem_{name}_max_difference_K"] = delta.tolist()
    if lbm is not None:
        jump, subtraction, flux = lbm_contact_jumps(lbm, k, dx, ny, west, east, contact_indices+1, resistances)
        if insulated:
            np.testing.assert_array_equal(flux[:, blocked[contact_indices]], 0.)
        np.testing.assert_allclose(flux, expected_flux, rtol=2e-10, atol=atol)
        np.testing.assert_allclose(jump, np.broadcast_to(expected, jump.shape), rtol=2e-10, atol=atol)
        results["lbm"] = dict(first_row_jump_K=jump[0].tolist(),
                              max_row_error_K=np.max(abs(jump-expected), axis=0).tolist(),
                              subtracted_first_row_K=subtraction[0].tolist(),
                              max_flux_error_W_m2=float(np.max(abs(flux-expected_flux))))
        for name, values, _ in samples:
            row[f"lbm_{name}_max_difference_K"] = np.max(abs(jump-values[:, contact_indices]), axis=0).tolist()
    if fem is not None:
        fem_jump, fem_flux, field_error = fem_insulated_contacts(
            fem, k, dx, west, east, contact_indices+1, resistances)
        np.testing.assert_array_equal(fem_flux[blocked[contact_indices]], 0.)
        np.testing.assert_allclose(fem_flux, 0., rtol=0., atol=atol)
        np.testing.assert_allclose(fem_jump, expected, rtol=0., atol=atol)
        results["fem"] = dict(jump_K=fem_jump.tolist(), flux_W_m2=fem_flux.tolist(),
                              jump_error_K=abs(fem_jump-expected).tolist(), max_field_error_K=field_error)
        for name, values, _ in samples:
            row[f"fem_{name}_max_difference_K"] = np.max(abs(fem_jump-values[:, contact_indices]), axis=0).tolist()
        if lbm is not None:
            row["fem_lbm_max_difference_K"] = np.max(abs(fem_jump-jump), axis=0).tolist()
    return row


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--sph-root", type=Path, default=siblings/"TensorSPH")
    parser.add_argument("--dem-root", type=Path, nargs="?", const=siblings/"TensorDEM",
                        help="also run the periodic fixed-particle thermal network")
    parser.add_argument("--lbm-root", type=Path, nargs="?", const=siblings/"TensorLBM",
                        help="also solve the D3Q7 streaming fixed point")
    parser.add_argument("--insulated", action="store_true", help="open one contact and retain finite resistance at the other")
    parser.add_argument("--fem-insulated-root", type=Path, nargs="?", const=siblings/"TensorFEM",
                        help="select insulated cases and include the transversely uniform LINE2 rod")
    args = parser.parse_args()
    sys.path[:0] = [str(root.resolve()/"src") for root in (args.fvm_root, args.sph_root, args.dem_root, args.lbm_root, args.fem_insulated_root) if root is not None]
    from tensorfvm.cht import energy
    from tensorsph import heat_conduction_2d as sph

    command = "python examples/fvm_sph_contact_jumps.py"
    versions = dict(physics=provenance(__file__), fvm=provenance(energy.__file__), sph=provenance(sph.__file__))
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

    contacts = ((1e-15, 0.), (1e-15, .25), (.25, 1e-15))
    fem = None
    if args.fem_insulated_root is not None:
        from tensorfem import thermal as fem
        versions["fem"] = provenance(fem.__file__)
        command += " --fem-insulated-root"
    if args.insulated or fem is not None:
        contacts = ((np.inf, .25), (.25, np.inf))
        command += " --insulated"

    runs = [measure(energy, sph, n, r, sign, dem=dem, lbm=lbm, fem=fem) for n in (8, 16, 32)
            for r in contacts for sign in (-1., 1.)]
    print(json.dumps(dict(command=command, runs=runs, versions=versions, passed=True), indent=2, allow_nan=False))
