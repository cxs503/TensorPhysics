"""Verify the finite-resistance approach to an insulating D3Q7 contact in a three-layer slab."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from conduction_provenance import provenance
from fvm_sph_contact_jumps import lbm_contact_jumps


def measure(lbm, n, blocked, direction, resistance):
    dx = 1/n
    faces = np.array([n//4, 3*n//4])
    k = np.repeat([2., .5, 4.], [n//4, n//2, n//4])
    contacts = np.full(2, .25)
    contacts[blocked] = resistance
    west, east = 300.+direction, 300.
    jump, traces, flux = lbm_contact_jumps(lbm, k, dx, 4, west, east, faces, contacts)

    # Each connected component has one prescribed wall when the link is cut.
    # Finite links instead carry a common flux set by the series resistance.
    if np.isinf(resistance):
        expected_flux = 0.
        expected_jump = np.zeros(2)
        expected_jump[blocked] = direction
        np.testing.assert_array_equal(flux[:, blocked], 0.)
    else:
        expected_flux = direction/(.25/2 + .5/.5 + .25/4 + sum(contacts))
        expected_jump = contacts*expected_flux

    reference = np.broadcast_to(expected_jump, jump.shape)
    np.testing.assert_allclose(jump, reference, rtol=0., atol=1e-11)
    np.testing.assert_allclose(traces, reference, rtol=0., atol=1e-11)
    np.testing.assert_allclose(flux, expected_flux, rtol=0., atol=2e-11)
    if np.isfinite(resistance):
        # The finite high-resistance link still carries a signed leakage flux.
        np.testing.assert_allclose(flux[:, blocked], expected_flux, rtol=2e-10, atol=0.)
    return dict(n=n, west_K=west, east_K=east, varied_face=int(faces[blocked]),
                varied_resistance_m2_K_W="infinity" if np.isinf(resistance) else resistance,
                reference_flux_W_m2=expected_flux, reference_jump_K=expected_jump.tolist(),
                max_jump_error_K=np.max(abs(jump-reference), axis=0).tolist(),
                max_trace_difference_error_K=np.max(abs(traces-reference), axis=0).tolist(),
                max_flux_error_W_m2=np.max(abs(flux-expected_flux), axis=0).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lbm-root", type=Path, default=Path(__file__).resolve().parents[2]/"TensorLBM")
    args = parser.parse_args()
    sys.path.insert(0, str(args.lbm_root.resolve()/"src"))
    from tensorlbm import thermal_common as lbm

    runs = [measure(lbm, n, blocked, sign, resistance)
            for n in (8, 16, 32) for blocked in (0, 1) for sign in (-1., 1.)
            for resistance in (1e2, 1e6, 1e12, np.inf)]
    versions = dict(physics=provenance(__file__), steady_step=provenance(lbm_contact_jumps.__code__.co_filename),
                    lbm=provenance(lbm.__file__))
    print(json.dumps(dict(command="python examples/lbm_insulating_contact_limit.py", versions=versions,
                          fixed_contact_resistance_m2_K_W=.25, runs=runs, passed=True), indent=2, allow_nan=False))
