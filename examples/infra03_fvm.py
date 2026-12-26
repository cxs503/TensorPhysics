"""CPU comparison with TensorFVM's upwind transport and geometric area projection.

Run from TensorPhysics with PYTHONPATH=src:../TensorFVM/src python examples/infra03_fvm.py
using the pinned TensorFVM checkout. The full fine grid is used only as an
independent reference. Coupled transport evolves a local patch and one ghost column.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tensorfvm import overset_flux, registry, two_phase_vof
from tensorphysics.grid_to_grid_remap.cartesian import NestedPatch2D

REVISION = "ca7a91d8ae96634f5a2651de8b31d954044c28ee"
PINS = {
    two_phase_vof: "cd4360119696505743ed63f76e5f2c43572441a3b9c1c05551c0d19240ca6d38",
    overset_flux: "3ce9ee79c9dccb24bd8c0dae2674478a979f3f230950e466851b197a4bc77f95",
    registry: "ef3223f2133abda0da63a1386225cf0c7ad441fa80bcf4a7db67fb403561b4ce",
}
NY, NX = 12, 26
DX, DY = 0.25, 0.125
BOX = (6, 17, 3, 9)
RATIO = 2
STEPS = 8


def rectangles(scale):
    y, x = np.indices((NY * scale, NX * scale))
    width = np.array([DX, DY]) / scale
    lo = np.column_stack([x.ravel(), y.ravel()]) * width
    return np.stack([lo, lo + width], axis=1)


def transport(scale, local=False):
    x0, x1, y0, y1 = (k * scale for k in BOX)
    h, w = NY * scale, NX * scale
    if local:
        h, w = y1 - y0, x1 - x0 + 1
        x0, x1, y0, y1 = 1, w, 0, h
    solver = two_phase_vof.VOFTransport(h, w, DX / scale, DY / scale, scheme="upwind")
    u = torch.ones((h, w + 1), dtype=torch.float64)
    v = torch.zeros((h + 1, w), dtype=torch.float64)

    def advance(alpha, cfl=1.0):
        return solver.advect(alpha, u, v, cfl * DX / scale)

    def transfers(alpha, cfl):
        # With u=1, VOF upwind uses the cell immediately west of each face.
        y = slice(y0, y1)
        q = solver.face_flux_x(u) * (cfl * DX / scale)
        zeros = alpha.new_zeros(x1 - x0)
        return {"west": -q[y, x0] * alpha[y, x0 - 1],
                "east": q[y, x1] * alpha[y, x1 - 1],
                "south": zeros, "north": zeros}

    return solver, advance, transfers


def check_reflux(patch, coarse, fine, fine_cells):
    # Test the ledger on independent trajectories at non-unit CFL. Each
    # corrected state is a one-step diagnostic, never fed to the next step.
    _, step, flux = transport(1)
    _, substep, subflux = transport(RATIO)
    worst_before = worst_after = 0.0
    area = DX * DY
    for _ in range(STEPS):
        old = patch.integral(coarse, fine[fine_cells], cell_area=area)
        parent = flux(coarse, 0.5)
        coarse = step(coarse, 0.5)
        children = []
        for _ in range(RATIO):
            children.append(subflux(fine, 0.5))
            fine = substep(fine, 0.5)
        raw = patch.integral(coarse, fine[fine_cells], cell_area=area)
        child = {key: torch.stack([sub[key] for sub in children]) for key in parent}
        corrected = patch.reflux(coarse, parent, child, cell_area=area)
        new = patch.integral(corrected, fine[fine_cells], cell_area=area)
        torch.testing.assert_close(new, old, rtol=0, atol=1e-13)
        worst_before = max(worst_before, float((raw - old).abs()))
        worst_after = max(worst_after, float((new - old).abs()))
    if not worst_before > 1e-6:
        raise AssertionError("no interface mismatch detected")
    return dict(cfl=0.5, max_raw_step_error=worst_before, max_reflux_step_error=worst_after)


def coupled_transport(patch, initial, fine, cells, project):
    # Positive x upwind needs only the west ghost column. One coarse donor
    # supplies all its subfaces at both substeps. Its integrated payment must
    # match exactly. East outflow is evolved by the child, then refluxed.
    steps, cfl, area = 14, 0.5, DX * DY
    _, advance, flux = transport(1)
    _, local_step, local_flux = transport(RATIO, local=True)
    _, fine_step, _ = transport(RATIO)
    x0, _, y0, y1 = BOX
    volume = float(initial.sum()) * area

    def evolve(reflux):
        coarse, child = initial.clone(), fine[cells].clone()
        drift = inflow = outflow = 0.0
        for _ in range(steps):
            if coarse[:, (0, -1)].abs().max() != 0:
                raise AssertionError("external boundary flux would invalidate the budget")
            parent = flux(coarse, cfl)
            ghost = coarse[y0:y1, x0-1:x0].repeat_interleave(RATIO, dim=0)
            coarse = advance(coarse, cfl)
            records = []
            for _ in range(RATIO):
                state = torch.cat((ghost, child), dim=1)
                records.append(local_flux(state, cfl))
                child = local_step(state, cfl)[:, 1:]
            faces = {k: torch.stack([r[k] for r in records]) for k in parent}
            west = faces["west"].reshape(RATIO, y1-y0, RATIO).sum((0, 2))
            torch.testing.assert_close(west, parent["west"], rtol=0, atol=1e-15)
            inflow -= float(west.sum())
            outflow += float(faces["east"].sum())
            if reflux:
                coarse = patch.reflux(coarse, parent, faces, cell_area=area)
            coarse = patch.composite(coarse, child)
            for field in (coarse, child):
                if not bool(((field >= 0) & (field <= 1)).all()):
                    raise AssertionError("invalid volume fraction")
            total = float(patch.integral(coarse, child, cell_area=area))
            drift = max(drift, abs(total - volume))
        return coarse, drift, inflow, outflow

    result, drift, inflow, outflow = evolve(True)
    _, control, _, _ = evolve(False)
    if not (drift < 1e-13 and control > 1e-6 and min(inflow, outflow) > 1e-6):
        raise AssertionError("failed feedback or inactive boundary")
    # One coarse step translates exactly one fine cell. The original compact
    # field stays inside the domain, so the exact shift needs no extrapolation.
    exact = project(torch.nn.functional.pad(fine[:, :-steps], (steps, 0)))
    uniform_coarse, uniform_fine = initial, fine
    for _ in range(steps):
        uniform_coarse = advance(uniform_coarse, cfl)
        for _ in range(RATIO):
            uniform_fine = fine_step(uniform_fine, cfl)
    errors = {name: float((field - exact).abs().sum()) * area / volume
              for name, field in (("coarse", uniform_coarse), ("local", result),
                                  ("fine", project(uniform_fine)))}
    if not errors["local"] < errors["coarse"]:
        raise AssertionError("local refinement did not improve the translation")
    return dict(coarse_steps=steps, fine_steps=RATIO * steps, time=steps*cfl*DX,
                cfl=cfl, local_shape=list(fine[cells].shape), west_ghost_columns=1,
                west_inflow=inflow, east_outflow=outflow, max_volume_drift=drift,
                no_reflux_max_volume_drift=control, relative_l1_vs_exact_shift=errors)


def run():
    for module, digest in PINS.items():
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected TensorFVM {REVISION} for {module.__name__}")
    patch = NestedPatch2D(shape=(NY, NX), box=BOX, ratio=RATIO)
    x0, x1, y0, y1 = BOX
    cells = (slice(y0, y1), slice(x0, x1))
    fine_cells = (slice(y0 * RATIO, y1 * RATIO), slice(x0 * RATIO, x1 * RATIO))
    mortar = overset_flux.PlanarFluxTransfer.build(
        rectangles(RATIO), rectangles(1), normal_sign=1
    )

    def project(alpha):
        # Use the independent rectangular overlap matrix on cell integrals.
        q = alpha.numpy().ravel() * mortar.donor_measure
        return torch.from_numpy((mortar.transfer(q) / mortar.receiver_measure).reshape(NY, NX))

    coarse_solver, advance_coarse, _ = transport(1)
    fine_solver, advance_fine, _ = transport(RATIO)
    y, x = torch.meshgrid(torch.arange(NY * RATIO, dtype=torch.float64),
                          torch.arange(NX * RATIO, dtype=torch.float64), indexing="ij")
    # Compact sloping volume-fraction profile remains clear of both outer x faces.
    fine = (1 - ((x - 14) / 9).square() - ((y - 11) / 5).square()).clamp_min(0)
    initial = project(fine)
    reflux = check_reflux(patch, initial, fine, fine_cells)
    coupled = coupled_transport(patch, initial, fine, fine_cells, project)
    coarse = initial.clone()
    volume = fine_solver.total_volume(fine)
    restriction_error = composite_error = volume_error = stale_error = 0.0
    patch_volumes = [coarse_solver.total_volume(initial[cells])]
    for _ in range(STEPS):
        coarse = advance_coarse(coarse)
        for _ in range(RATIO):
            fine = advance_fine(fine)
        expected = project(fine)
        torch.testing.assert_close(coarse, expected, rtol=0, atol=1e-13)
        # An outdated covered region must be replaced, never double counted.
        lagged = coarse.clone()
        lagged[cells] = initial[cells]
        stale_error = max(stale_error, abs(coarse_solver.total_volume(lagged) - volume))
        section = fine[fine_cells]
        restricted = patch.restrict(section)
        joined = patch.composite(lagged, section)
        torch.testing.assert_close(restricted, expected[cells], rtol=0, atol=1e-13)
        torch.testing.assert_close(joined, expected, rtol=0, atol=1e-13)
        restriction_error = max(restriction_error, float((restricted - expected[cells]).abs().max()))
        composite_error = max(composite_error, float((joined - expected).abs().max()))
        patch_volumes.append(fine_solver.total_volume(section))
        total = patch.integral(lagged, section, cell_area=DX * DY)
        for value in (coarse_solver.total_volume(joined), fine_solver.total_volume(fine), float(total)):
            if not abs(value - volume) <= 1e-13 * volume:
                raise AssertionError("phase-volume drift")
            volume_error = max(volume_error, abs(value - volume))
    if not (max(patch_volumes) - min(patch_volumes) > 0 and stale_error > 1e-3 * volume):
        raise AssertionError("transport did not exercise the patch boundary")
    return dict(tensorfvm=REVISION, shape_yx=[NY, NX], spacing_xy=[DX, DY], box=BOX,
                ratio=RATIO, coarse_steps=STEPS, fine_steps=RATIO * STEPS, time=DX * STEPS,
                cfl=1, phase_volume=volume, patch_volumes=patch_volumes,
                stale_volume_error=stale_error, max_restriction_error=restriction_error,
                max_composite_error=composite_error, max_volume_error=volume_error,
                reflux=reflux, coupled=coupled, scope="CPU FP64 transfer and coupled upwind x-translation.")


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
