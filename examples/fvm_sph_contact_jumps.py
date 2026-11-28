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
    links, _ = dem.cell_centered_slab_network(np.full(len(k), dx), k, 1.,
                                              area=dx, contact_resistance=r)
    rx = np.broadcast_to(links[:, None], (len(k)+1, ny))
    ry = np.broadcast_to((1/np.pad(k, (1, 1), mode="edge"))[:, None], (len(k)+2, ny))
    field = dem.lattice_network_temperatures(len(k)+2, ny, (rx, ry), west, east, periodic_y=True)
    center = field[1:-1].T
    power = -np.diff(center, axis=1)/links[1:-1]
    jump = dem.slab_contact_temperature_jumps(power, r, area=dx)
    half = .5/k  # half-cell K/W for square cells of unit depth
    left = center[:, :-1]-power*half[:-1]
    right = center[:, 1:]+power*half[1:]
    return jump, left-right


def measure(energy, sph, n, resistances, direction, *, dem=None):
    # The first and last materials occupy a quarter metre; the middle occupies half.
    dx, ny = 1/n, 4
    k = np.repeat([2., .5, 4.], [n//4, n//2, n//4])
    contact_indices = np.array([n//4-1, 3*n//4-1])
    r = np.zeros(n-1)
    r[contact_indices] = resistances
    west, east = 300.+direction, 300.
    expected_flux = direction/(.25/2 + .5/.5 + .25/4 + sum(resistances))
    expected = expected_flux*r[contact_indices]

    widths, heights = np.full(n, dx), np.full(ny, dx)
    contact = np.tile(r, (ny, 1))
    bc = dict(west=dict(type="dirichlet", values=west), east=dict(type="dirichlet", values=east))
    _, info = energy.solve_steady_energy(widths, heights, np.tile(k, (ny, 1)),
        np.zeros((ny, n+1)), np.zeros((ny+1, n)), bc, contact_resistance_x=contact,
        return_interior_power=True, return_interior_traces=True)
    fv = energy.interior_contact_temperature_jumps(widths, heights, info["interior_power"],
                                                  contact_resistance_x=contact)["x"]
    fv_left, fv_right = info["interior_traces"]["x"]

    temperature, flux = sph.solve_harmonic_layered_slab(
        torch.zeros((ny, n), dtype=torch.float64), dx, (west, east), 0.,
        conductivity=k, volumetric_heat_capacity=1., contact_resistance_x=r, return_x_flux="by_row")
    sp = sph.layered_slab_contact_jumps(flux, r).numpy()
    sp_left, sp_right = sph.layered_slab_contact_temperatures(temperature, flux, dx, k)
    # Real driving data at zero frequency must give real jumps on every row.
    np.testing.assert_array_equal(sp.imag, 0.)

    results = {}
    samples = [("fvm", fv, fv_left-fv_right), ("sph", sp.real, (sp_left-sp_right).real.numpy())]
    if dem is not None:
        particle, subtraction = dem_contact_jumps(dem, k, r, dx, ny, west, east)
        samples.append(("dem", particle, subtraction))
    for name, values, subtraction in samples:
        error = np.max(abs(values[:, contact_indices]-expected), axis=0)
        np.testing.assert_allclose(values, np.broadcast_to(expected_flux*r, values.shape), rtol=2e-10, atol=0.)
        results[name] = dict(first_row_jump_K=values[0, contact_indices].tolist(),
                             max_row_error_K=error.tolist(),
                             subtracted_first_row_K=subtraction[0, contact_indices].tolist())
    difference = np.max(abs(fv[:, contact_indices]-sp.real[:, contact_indices]), axis=0)
    row = dict(n=n, rows=ny, west_K=west, east_K=east, resistance_m2_K_W=list(resistances),
                reference_jump_K=expected.tolist(), solvers=results, max_solver_difference_K=difference.tolist())
    if dem is not None:
        for name, values, _ in samples[:2]:
            delta = np.max(abs(particle[:, contact_indices]-values[:, contact_indices]), axis=0)
            row[f"dem_{name}_max_difference_K"] = delta.tolist()
    return row


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--sph-root", type=Path, default=siblings/"TensorSPH")
    parser.add_argument("--dem-root", type=Path, nargs="?", const=siblings/"TensorDEM",
                        help="also run the periodic fixed-particle thermal network")
    args = parser.parse_args()
    sys.path[:0] = [str(root.resolve()/"src") for root in (args.fvm_root, args.sph_root, args.dem_root) if root is not None]
    from tensorfvm.cht import energy
    from tensorsph import heat_conduction_2d as sph

    command = "python examples/fvm_sph_contact_jumps.py"
    versions = dict(physics=provenance(__file__), fvm=provenance(energy.__file__), sph=provenance(sph.__file__))
    dem = None
    if args.dem_root is not None:
        from tensordem.thermal import contact_chain as dem
        versions["dem"] = provenance(dem.__file__)
        command += " --dem-root"

    runs = [measure(energy, sph, n, r, sign, dem=dem) for n in (8, 16, 32)
            for r in ((1e-15, 0.), (1e-15, .25), (.25, 1e-15)) for sign in (-1., 1.)]
    print(json.dumps(dict(command=command, runs=runs, versions=versions, passed=True), indent=2, allow_nan=False))
