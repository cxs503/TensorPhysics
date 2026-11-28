"""Verify FEM, FVM, DEM, SPH and optional DG and LBM against the same unequal-capacity, finite-contact mode."""
import argparse
import json
import math

import torch

from tensordem.thermal import contact_chain
from tensorfem import thermal
from tensorfvm.cht import energy
from tensorsph import heat_conduction_2d as sph
from conduction_provenance import provenance

A = 1.5 * math.pi
B = 4 * math.pi / 3
CAPACITY = 4 * (B / A)**2
AMPLITUDE = A * math.cos(A/2) / (4 * B * math.cos(B/2))
JUMP = math.sin(A/2) + AMPLITUDE * math.sin(B/2)
RESISTANCE = JUMP / (-A * math.cos(A/2))
END = .015
DECAY = math.exp(-A**2 * END)
INITIAL_LAYER_HEAT = ((1 - math.cos(A/2))/A, -CAPACITY * AMPLITUDE * (1 - math.cos(B/2))/B)
INITIAL_HEAT = sum(INITIAL_LAYER_HEAT)


def mode(x_left, x_right):
    return torch.cat((torch.sin(A*x_left), -AMPLITUDE*torch.sin(B*(1-x_right))))


def wall_heat_errors(time, wall_heat):
    # Inward Fourier flux at x=0 and x=1, integrated from t=0.
    initial_flux = time.new_tensor([-A, 4*AMPLITUDE*B])
    integral = -torch.expm1(-A**2 * time[1:]) / A**2
    error = (wall_heat.cumsum(dim=0) - integral[:, None]*initial_flux).abs().amax(dim=0)
    return {"wall_heat_relative_error": float((error / (integral[-1]*initial_flux).abs()).max()),
            "max_west_wall_heat_error_J_m2": float(error[0]),
            "max_east_wall_heat_error_J_m2": float(error[1])}


def layer_storage_audit(time, left_storage, right_storage, wall_heat, contact_heat):
    left = left_storage - (wall_heat[:, 0] - contact_heat)
    right = right_storage - (wall_heat[:, 1] + contact_heat)
    exact = torch.expm1(-A**2 * time[1:, None]) * time.new_tensor(INITIAL_LAYER_HEAT)
    measured = torch.stack((left_storage, right_storage), dim=1).cumsum(dim=0)
    error = (measured - exact).abs().amax(dim=0)
    return {"layer_balance_residual_J_m2": float(torch.maximum(left.abs().max(), right.abs().max())),
            "max_left_storage_change_error_J_m2": float(error[0]),
            "max_right_storage_change_error_J_m2": float(error[1]),
            "layer_storage_relative_error": float((error/exact[-1].abs()).max())}


def axial_face_audit(time, storage, interior_heat, walls):
    """Check the signed heat through each interior cut and storage in every column."""
    n = storage.shape[1]
    x = torch.arange(1, n, dtype=time.dtype)/n
    flux = torch.where(x <= .5, -A*torch.cos(A*x), -4*AMPLITUDE*B*torch.cos(B*(1-x)))
    integral = -torch.expm1(-A**2*time[1:])/A**2
    error = (interior_heat.cumsum(dim=0) - integral[:, None]*flux).abs()
    signed_faces = torch.cat((walls[:, :1], interior_heat, -walls[:, 1:]), dim=1)
    residual = storage + signed_faces.diff(dim=1)
    return {"max_interior_heat_error_J_m2": float(error.max()),
            "column_balance_residual_J_m2": float(residual.abs().max())}


def fem(n):
    mid = n // 2
    x = torch.linspace(0, 1, n + 1, dtype=torch.float64)
    nodes = torch.cat((x[:mid+1], x[mid:]))
    idx = torch.cat((torch.arange(mid), torch.arange(mid+1, n+1)))
    model = thermal.ThermalModel(
        nodes[:, None], torch.stack((idx, idx+1), dim=1),
        x.new_tensor([1., 4.]).repeat_interleave(mid), 1.,
        x.new_tensor([1., CAPACITY]).repeat_interleave(mid),
        torch.tensor([0, n+1]), x.new_zeros(2),
        contact_pairs=torch.tensor([[mid, mid+1]]), contact_conductance=1/RESISTANCE)
    initial = mode(x[:mid+1], x[mid:])
    time = torch.linspace(0, END, n+1, dtype=x.dtype)
    result = thermal.solve_transient_thermal(model, time, initial, theta=.5)
    history = result.temperature
    final = history[-1]
    delta = final - initial
    heat = torch.trapezoid(delta[:mid+1], x[:mid+1]) + CAPACITY * torch.trapezoid(delta[mid+1:], x[mid:])
    transfer = thermal.thermal_contact_pair_power(model, history)[:, 0]
    interval_heat = thermal.thermal_contact_pair_heat_steps(model, result)[:, 0]
    audit = native_contact_history(time, history[:, mid], history[:, mid+1], transfer, interval_heat)
    wall_heat = result.nodal_reaction_heat_steps()[:, [0, -1]]
    change = history.diff(dim=0)
    audit.update(wall_heat_errors(time, wall_heat))
    audit.update(layer_storage_audit(
        time, torch.trapezoid(change[:, :mid+1], x[:mid+1]),
        CAPACITY * torch.trapezoid(change[:, mid+1:], x[mid:]), wall_heat, interval_heat))
    return final, initial, final[mid] - final[mid+1], heat, audit


def dem(n):
    # Unit area. Each segment contributes half its capacity to each end;
    # the zero-thickness contact links two coincident, distinct nodes.
    mid = n // 2
    x = torch.linspace(0, 1, n+1, dtype=torch.float64)
    initial = mode(x[:mid+1], x[mid:])
    resistance = x.new_full((n+1,), 1/n)
    resistance[mid] = RESISTANCE
    resistance[mid+1:] /= 4
    capacity = x.new_full((n+2,), 1/n)
    capacity[mid+1:] *= CAPACITY
    capacity[[0, mid, mid+1, n+1]] *= .5
    time = torch.linspace(0, END, n+1, dtype=x.dtype)
    history, link_heat = contact_chain.transient_contact_temperatures(
        resistance, capacity, time, initial, t_left=0., t_right=0., return_link_heat=True)
    field = torch.from_numpy(history)
    heat = torch.from_numpy(link_heat)
    left, right = field[:, mid], field[:, mid+1]
    audit = native_contact_history(time, left, right, (left-right)/RESISTANCE, heat[:, mid])
    storage = field.diff(dim=0) * capacity
    # Positive link heat flows to the right. Both prescribed end nodes
    # stay at zero, so their assigned half-cell capacities store no heat.
    wall_heat = torch.stack((heat[:, 0], -heat[:, -1]), dim=1)
    audit.update(wall_heat_errors(time, wall_heat))
    audit.update(layer_storage_audit(
        time, storage[:, :mid+1].sum(dim=1), storage[:, mid+1:].sum(dim=1), wall_heat, heat[:, mid]))
    final = field[-1]
    return final, initial, left[-1]-right[-1], (capacity * (final-initial)).sum(), audit


def cell_data(n):
    mid, dx = n // 2, 1/n
    x = (torch.arange(n, dtype=torch.float64) + .5) * dx
    initial = mode(x[:mid], x[mid:])
    cp = x.new_tensor([1., CAPACITY]).repeat_interleave(mid)
    k = x.new_tensor([1., 4.]).repeat_interleave(mid)
    faces = x.new_zeros(1, n-1)
    faces[0, mid-1] = RESISTANCE
    return dx, initial, k, cp, faces


def cell_result(final, initial, cp, dx):
    mid = len(final) // 2
    left = final[mid-1] + .5 * (final[mid-1] - final[mid-2])
    right = final[mid] - .5 * (final[mid+1] - final[mid])
    return final, initial, left-right, dx * (cp * (final - initial)).sum()


def fvm(n):
    dx, initial, k, cp, faces = cell_data(n)
    bc = {s: {"type": "dirichlet", "values": 0.} for s in ("west", "east")}
    time = torch.linspace(0, END, n+1, dtype=initial.dtype)
    history, power, heat, traces = energy.solve_transient_conduction(
        initial.new_full((n,), dx), [1.], k, cp, bc, time, initial, contact_resistance_x=faces,
        return_interior_power=True, return_face_heat=True, return_interior_traces=True)
    cut = n//2 - 1
    left, right = (torch.from_numpy(t[:,0,cut]) for t in traces["x"])
    transfer = torch.from_numpy(power["x"][:,0,cut])
    interior_heat = torch.from_numpy(heat["interior"]["x"][:, 0])
    interval_heat = interior_heat[:, cut]
    audit = native_contact_history(time, left, right, transfer, interval_heat)
    wall_heat = torch.stack([torch.from_numpy(heat["wall"][side][:, 0])
                             for side in ("west", "east")], dim=1)
    field = torch.from_numpy(history[:, 0])
    storage = dx * cp * field.diff(dim=0)
    audit.update(axial_face_audit(time, storage, interior_heat, wall_heat))
    audit.update(wall_heat_errors(time, wall_heat))
    audit.update(layer_storage_audit(
        time, storage[:, :n//2].sum(dim=1), storage[:, n//2:].sum(dim=1), wall_heat, interval_heat))
    final = field[-1]
    return (*cell_result(final, initial, cp, dx), audit)


def dg(n):
    from tensordg import poisson_2d_bc, transient_diffusion_2d

    dx, samples, k, cp, contacts = cell_data(n)
    mid = n // 2
    time = torch.linspace(0, END, n+1, dtype=samples.dtype)
    options = dict(bc=dict(left="dirichlet", right="dirichlet", bottom="neumann", top="neumann"),
                   conductivity=k[:, None].repeat(1, 2),
                   contact_resistance={"x": contacts.T.repeat(1, 2)})

    def initial_temperature(x, y):
        return torch.where(x < .5, torch.sin(A*x), -AMPLITUDE*torch.sin(B*(1-x)))

    _, _, states, stage_means = transient_diffusion_2d.solve_transient_diffusion_2d(
        initial_temperature, time, ncells=(n, 2), degree=1, capacity=cp[:, None].repeat(1, 2),
        method="sdirk2", return_interval_means=True, **options)
    # Average the two equal-width rows; the transverse linear mode integrates to zero.
    x_modes = states[..., 0].mean(dim=2)
    cells = x_modes[..., 0]
    left = x_modes[:, mid-1].sum(dim=1)
    right = x_modes[:, mid, 0] - x_modes[:, mid, 1]
    face_heats = []
    for dt, stage in zip(time.diff(), stage_means):
        power, _ = poisson_2d_bc.poisson_face_powers_2d(stage, **options)
        face_heats.append(dt * power.sum(dim=1))
    axial_heat = torch.stack(face_heats)
    west, contact, east = axial_heat[:, [0, mid, n]].T
    walls = torch.stack((west, -east), dim=1)
    storage = dx * cp * cells.diff(dim=0)
    audit = native_contact_history(time, left, right, (left-right)/RESISTANCE, contact)
    audit.update(wall_heat_errors(time, walls))
    audit.update(layer_storage_audit(
        time, storage[:, :mid].sum(dim=1), storage[:, mid:].sum(dim=1), walls, contact))
    audit.update(axial_face_audit(time, storage, axial_heat[:, 1:-1], walls))
    # Compare the constant modal coefficients to analytic cell averages.
    wave = samples.new_tensor([A, B]).repeat_interleave(mid)
    reference = samples * torch.sinc(wave * dx / (2*math.pi))
    return cells[-1], reference, left[-1]-right[-1], storage.sum(), audit


def native_contact_history(time, left, right, power, interval_heat):
    decay = torch.exp(-A**2*time)
    flux0 = -A*math.cos(A/2)
    exact_heat = flux0*(-torch.expm1(-A**2*time[1:]))/A**2
    trace_error = torch.maximum((left-math.sin(A/2)*decay).abs(),
                                (right+AMPLITUDE*math.sin(B/2)*decay).abs())
    return {
        "final_transfer_W_m2": float(power[-1]),
        "max_trace_error_K": float(trace_error.max()),
        "max_flux_error_W_m2": float((power-flux0*decay).abs().max()),
        "max_cumulative_heat_error_J_m2": float((interval_heat.cumsum(0)-exact_heat).abs().max()),
    }


def lattice(n):
    from tensorlbm import thermal_common as lbm

    dx, samples, k, cp, _ = cell_data(n)
    mid = n//2
    steps = math.ceil(8 * END / dx**2)
    dt = END / steps
    time = torch.linspace(0, END, steps+1, dtype=samples.dtype)
    x = (torch.arange(n, dtype=samples.dtype)+.5)*dx
    wave = samples.new_tensor([A, B]).repeat_interleave(mid)
    average_factor = torch.sinc(wave*dx/(2*math.pi))
    initial = samples * average_factor
    field = initial[None, None, :]
    zero = torch.zeros_like(field)
    derivative = torch.where(x < .5, A*torch.cos(A*x), AMPLITUDE*B*torch.cos(B*(1-x)))
    gradient = torch.stack(((derivative*average_factor).reshape_as(field), zero, zero))
    tau = .5 + 4*(k/cp)*dt/dx**2
    g = lbm.thermal_gradient_initialization_3d(field, zero, zero, zero, gradient, tau_T=tau, spacing=dx)
    walls = initial.new_empty(steps, 2)
    cell_storage = initial.new_empty(steps, n)
    interior_heat = initial.new_empty(steps, n-1)
    flux = initial.new_empty(steps)
    for step in range(steps):
        post = lbm.thermal_collide_bgk_3d(g, field, zero, zero, zero, tau)
        g, crossing = lbm.thermal_contact_plane_3d(
            lbm.thermal_stream_3d(post), "x", mid, RESISTANCE, dt=dt, spacing=dx,
            volumetric_heat_capacity=(1., CAPACITY))
        g, (west, east) = lbm.thermal_temperature_wall_pair_3d(
            g, "x", (0., 0.), dt=dt, spacing=dx, volumetric_heat_capacity=(1., CAPACITY))
        updated = lbm.thermal_macroscopic_3d(g)
        cell_storage[step] = dx * cp * (updated-field)[0, 0]
        fx, _, _ = lbm.thermal_link_fluxes_3d(post, streamed=g, dt=dt, spacing=dx, volumetric_heat_capacity=cp)
        interior_heat[step] = dt * fx[0, 0]
        walls[step] = dt * torch.stack((west.squeeze(), east.squeeze()))
        flux[step] = crossing.squeeze()
        field = updated
    contact_heat = dt*flux
    flux0 = -A*math.cos(A/2)
    exact_mean = flux0*torch.exp(-A**2*time[:-1])*(-math.expm1(-A**2*dt)/(A**2*dt))
    exact_heat = -flux0*torch.expm1(-A**2*time[1:])/A**2
    audit = {"max_step_mean_flux_error_W_m2": float((flux-exact_mean).abs().max()),
             "max_cumulative_heat_error_J_m2": float((contact_heat.cumsum(0)-exact_heat).abs().max()),
             "final_transfer_W_m2": float(1.5*flux[-1]-.5*flux[-2])}
    audit.update(wall_heat_errors(time, walls))
    audit.update(layer_storage_audit(time, cell_storage[:, :mid].sum(1), cell_storage[:, mid:].sum(1), walls, contact_heat))
    audit.update(axial_face_audit(time, cell_storage, interior_heat, walls))
    return (*cell_result(field[0, 0], initial, cp, dx), audit)


def particles(n):
    dx, initial, k, cp, faces = cell_data(n)
    offsets = sph.lattice_offsets(dx, 1.3 * dx)
    factor = sph.lattice_diffusion_factor_2d(1.3, dx, mode="moment")

    options = dict(conductivity=k, layered_x=True, contact_resistance_x=faces[0])
    walls = (0., 0.)
    mid = n // 2

    def interface_flux(field):
        power = sph.stencil_x_face_power_2d(field, offsets, dx, mid, walls, **options)
        return power / (dx * factor)

    field = initial[None, :]
    steps = math.ceil(END * (4/CAPACITY) / (.16 * dx**2))
    dt = END / steps
    wall_history = initial.new_empty(steps, 2)
    storage_history = initial.new_empty(steps, 2)
    contact_heat = initial.new_empty(steps)
    cumulative_heat = 0.
    flux0 = -A*math.cos(A/2)
    max_flux_error = max_heat_error = 0.
    for step in range(steps):
        rate = sph.stencil_rhs_2d(field, offsets, specific_heat=cp, x_wall_temperatures=walls,
                                  dx=dx, **options)
        midpoint = field + (.5 * dt / factor) * rate
        rate, wall_power = sph.stencil_rhs_with_wall_power_2d(
            midpoint, offsets, dx, walls, specific_heat=cp, **options)
        updated = field + (dt / factor) * rate
        flux = float(interface_flux(midpoint))
        cumulative_heat += dt * flux
        exact_flux = flux0 * math.exp(-A**2 * (step + .5) * dt)
        exact_heat = -flux0 * math.expm1(-A**2 * (step + 1) * dt) / A**2
        max_flux_error = max(max_flux_error, abs(flux-exact_flux))
        max_heat_error = max(max_heat_error, abs(cumulative_heat-exact_heat))
        storage = dx * cp * (updated-field)[0]
        wall_heat = dt * wall_power / (dx * factor)
        wall_history[step] = wall_heat
        storage_history[step] = torch.stack((storage[:mid].sum(), storage[mid:].sum()))
        contact_heat[step] = dt * flux
        if not math.isfinite(flux):
            raise ArithmeticError(f"nonfinite SPH transfer at step {step + 1}")
        field = updated
    audit = {"final_transfer_W_m2": float(interface_flux(field)),
             "max_midpoint_flux_error_W_m2": max_flux_error,
             "max_cumulative_heat_error_J_m2": max_heat_error}
    time = torch.linspace(0, END, steps+1, dtype=initial.dtype)
    audit.update(wall_heat_errors(time, wall_history))
    audit.update(layer_storage_audit(time, storage_history[:, 0], storage_history[:, 1], wall_history, contact_heat))
    return (*cell_result(field[0], initial, cp, dx), audit)


def interface_fluxes(field, n, *, node_centred):
    """Second-order, one-sided Fourier fluxes at the material interface."""
    # Distances into each rod from the interface, in units of dx, are
    # (0,1,2) for nodal data and (1/2,3/2,5/2) for cell-centred data.
    split = n // 2 + int(node_centred)
    weights = field.new_tensor([-1.5, 2., -.5] if node_centred else [-2., 3., -1.])
    grad_left = n * torch.dot(weights, field[split-3:split].flip((0,)))
    grad_right = n * torch.dot(weights, field[split:split+3])
    return float(grad_left), float(-4 * grad_right)


def main(extended=False, include_dg=False, include_lbm=False):
    runs = []
    exact_flux = -A * math.cos(A/2) * DECAY
    solvers = [("FEM", fem), ("FVM", fvm), ("DEM", dem), ("SPH", particles)]
    sources = [__file__, thermal.__file__, energy.__file__, contact_chain.__file__, sph.__file__]
    if include_dg:
        from tensordg import poisson_2d_bc, transient_diffusion_2d
        solvers.append(("DG", dg))
        sources.extend((poisson_2d_bc.__file__, transient_diffusion_2d.__file__))
    if include_lbm:
        from tensorlbm import thermal_common
        solvers.append(("LBM", lattice))
        sources.append(thermal_common.__file__)
    for name, solve in solvers:
        previous = None
        for n in ((16, 32, 64, 128) if extended else (16, 32, 64)):
            final, initial, jump, heat, native = solve(n)
            errors = {"temperature_K": float((final - DECAY * initial).abs().max()),
                      "jump_K": abs(float(jump) - DECAY * JUMP),
                      "heat_change_J_m2": abs(float(heat) - (DECAY - 1) * INITIAL_HEAT)}
            flux_left, flux_right = interface_fluxes(final, n, node_centred=name in ("FEM", "DEM"))
            audit = {"left_W_m2": flux_left, "right_W_m2": flux_right,
                     "left_relative_error": abs(flux_left / exact_flux - 1),
                     "right_relative_error": abs(flux_right / exact_flux - 1)}
            if name == "SPH":
                reference_gradients = interface_fluxes(DECAY * initial, n, node_centred=False)
                for side, value, reference_gradient in zip(("left", "right"), (flux_left, flux_right),
                                                           reference_gradients):
                    audit[f"{side}_gradient_truncation_W_m2"] = reference_gradient - exact_flux
                    audit[f"{side}_temperature_field_contribution_W_m2"] = value - reference_gradient
            audit["native_history"] = native
            flux = native["final_transfer_W_m2"]
            errors.update({k: v for k, v in native.items() if k.startswith("max_")})
            audit["contact_transfer_W_m2"] = flux
            audit["contact_transfer_relative_error"] = abs(flux / exact_flux - 1)
            errors["contact_transfer_relative"] = audit["contact_transfer_relative_error"]
            passed = all(math.isfinite(v) for v in errors.values())
            passed &= native["layer_balance_residual_J_m2"] < 1e-12
            if name in ("FVM", "DG", "LBM"):
                passed &= native["column_balance_residual_J_m2"] < 1e-12
                if n >= 64:
                    passed &= errors["max_interior_heat_error_J_m2"] < 1e-4
            if previous:
                passed &= all(v < previous[k]/3 for k, v in errors.items())
            if name == "LBM":
                audit["meets_total_storage_target"] = errors["heat_change_J_m2"] < 1e-5
            if n >= 64:
                storage_limit = 1e-5 * (128/n)**2 if name == "LBM" else 1e-5
                passed &= all(errors[k] < tol for k, tol in
                              (("temperature_K", .001), ("jump_K", .003), ("heat_change_J_m2", storage_limit),
                               ("contact_transfer_relative", .001)))
                passed &= native["wall_heat_relative_error"] < .001
                passed &= native["layer_storage_relative_error"] < .001
                if name in ("SPH", "LBM"):
                    # Apply the finest-grid limits with second-order mesh scaling.
                    scale = (128/n)**2
                    flux_key = "max_step_mean_flux_error_W_m2" if name == "LBM" else "max_midpoint_flux_error_W_m2"
                    passed &= (errors[flux_key] < .003 * scale
                               and errors["max_cumulative_heat_error_J_m2"] < .000025 * scale)
                else:
                    passed &= (errors["max_trace_error_K"] < .0006
                               and errors["max_flux_error_W_m2"] < .003
                               and errors["max_cumulative_heat_error_J_m2"] < .000025)
            runs.append({"solver": name, "cells": n, "errors": errors, "passed": passed,
                         "interface_flux_audit": audit})
            previous = errors
    print(json.dumps({"sources": [provenance(f) for f in sources],
                      "time_s": END, "analytic_interface_flux_W_m2": exact_flux, "analytic_jump_K": DECAY * JUMP,
                      "analytic_layer_heat_changes_J_m2": [(DECAY - 1)*value for value in INITIAL_LAYER_HEAT],
                      "analytic_heat_change_J_m2": (DECAY - 1) * INITIAL_HEAT, "runs": runs}, indent=2))
    return 0 if all(run["passed"] for run in runs) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="also run the 128-cell refinement")
    parser.add_argument("--dg", action="store_true", help="also verify the TensorDG SIPG strip")
    parser.add_argument("--lbm", action="store_true", help="also verify the TensorLBM D3Q7 slab")
    args = parser.parse_args()
    raise SystemExit(main(args.extended, args.dg, args.lbm))
