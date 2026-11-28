"""Verify signed steady contact jumps in a three-layer slab at a 300 K datum."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from conduction_provenance import provenance


def measure(energy, sph, n, resistances, direction):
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
    for name, values, subtraction in (("fvm", fv, fv_left-fv_right),
                                      ("sph", sp.real, (sp_left-sp_right).real.numpy())):
        error = np.max(abs(values[:, contact_indices]-expected), axis=0)
        np.testing.assert_allclose(values, np.broadcast_to(expected_flux*r, values.shape), rtol=2e-10, atol=0.)
        results[name] = dict(first_row_jump_K=values[0, contact_indices].tolist(),
                             max_row_error_K=error.tolist(),
                             subtracted_first_row_K=subtraction[0, contact_indices].tolist())
    difference = np.max(abs(fv[:, contact_indices]-sp.real[:, contact_indices]), axis=0)
    return dict(n=n, rows=ny, west_K=west, east_K=east, resistance_m2_K_W=list(resistances),
                reference_jump_K=expected.tolist(), solvers=results, max_solver_difference_K=difference.tolist())


if __name__ == "__main__":
    siblings = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fvm-root", type=Path, default=siblings/"TensorFVM")
    parser.add_argument("--sph-root", type=Path, default=siblings/"TensorSPH")
    args = parser.parse_args()
    sys.path[:0] = [str(root.resolve()/"src") for root in (args.fvm_root, args.sph_root)]
    from tensorfvm.cht import energy
    from tensorsph import heat_conduction_2d as sph

    runs = [measure(energy, sph, n, r, sign) for n in (8, 16, 32)
            for r in ((1e-15, 0.), (1e-15, .25), (.25, 1e-15)) for sign in (-1., 1.)]
    print(json.dumps(dict(command="python examples/fvm_sph_contact_jumps.py", runs=runs,
        versions=dict(physics=provenance(__file__), fvm=provenance(energy.__file__),
                      sph=provenance(sph.__file__)), passed=True), indent=2, allow_nan=False))
