"""Verify DG and optional FVM four-face heat balances for a decaying mode with counterflow across a contact."""
import argparse
import json
import math

import torch
from tensordg import poisson_2d_bc, transient_diffusion_2d

from conduction_provenance import provenance


AXIAL = 1.5 * math.pi
TRANSVERSE = math.pi
RATE = AXIAL**2 + TRANSVERSE**2
RESISTANCE = 1.25 * math.sin(AXIAL/2) / (-AXIAL*math.cos(AXIAL/2))


def axial_mode(x):
    return torch.where(x < .5, torch.sin(AXIAL*x), -.25*torch.sin(AXIAL*(1-x)))


def dg_solution(time, k, contact):
    nx, ny = k.shape
    options = dict(conductivity=k, contact_resistance={"x": contact},
                   bc=dict(left="dirichlet", right="dirichlet", bottom="neumann", top="neumann"))
    _, _, states, stages = transient_diffusion_2d.solve_transient_diffusion_2d(
        lambda a, b: axial_mode(a)*torch.cos(TRANSVERSE*b), time, ncells=(nx, ny), degree=1,
        capacity=k, method="sdirk2", return_interval_means=True, **options)

    def face_heats():
        for dt, stage in zip(time.diff(), stages):
            px, py = poisson_2d_bc.poisson_face_powers_2d(stage, **options)
            yield dt*px, dt*py

    return states[..., 0, 0], face_heats()


def fvm_solution(time, k, contact, initial):
    from tensorfvm.cht import energy

    nx, ny = k.shape
    bc = {side: {"type": "dirichlet", "values": 0.} for side in ("west", "east")}
    history, heat = energy.solve_transient_conduction(
        time.new_full((nx,), 1/nx), time.new_full((ny,), 1/ny), k.T, k.T, bc, time,
        initial.T, theta=.5, contact_resistance_x=contact.T, return_face_heat=True)
    # Convert inward wall heat to positive coordinate orientation. FVM arrays
    # use (time, y, x); the analytic face averages use (time, x, y).
    walls = {side: torch.from_numpy(values) for side, values in heat["wall"].items()}
    hx = torch.cat((walls["west"][:, :, None], torch.from_numpy(heat["interior"]["x"]),
                    -walls["east"][:, :, None]), dim=2)
    hy = torch.cat((walls["south"][:, None, :], torch.from_numpy(heat["interior"]["y"]),
                    -walls["north"][:, None, :]), dim=1)
    return torch.from_numpy(history).transpose(1, 2), zip(hx.transpose(1, 2), hy.transpose(1, 2))


def measure(nx, solver="DG"):
    ny = nx//2
    dx, dy = 1/nx, 1/ny
    x = torch.linspace(0, 1, nx+1, dtype=torch.float64)
    y = torch.linspace(0, 1, ny+1, dtype=x.dtype)
    xc = (x[1:]+x[:-1])/2
    k = torch.where(xc < .5, torch.ones_like(xc), 4.)[:, None].repeat(1, ny)
    contact = x.new_zeros(nx-1, ny)
    contact[nx//2-1] = RESISTANCE
    time = torch.linspace(0, .03, nx+1, dtype=x.dtype)
    # Exact cell and face averages of each spatial factor.
    axial_mean = axial_mode(xc)*math.sin(AXIAL*dx/2)/(AXIAL*dx/2)
    transverse_mean = torch.sin(TRANSVERSE*y).diff()/(TRANSVERSE*dy)
    initial = axial_mean[:, None]*transverse_mean
    flux_x = -AXIAL*torch.cos(AXIAL*torch.minimum(x, 1-x))[:, None]*transverse_mean
    flux_y = TRANSVERSE*k[:, :1]*axial_mean[:, None]*torch.sin(TRANSVERSE*y)
    if solver == "FVM":
        cells, face_heats = fvm_solution(time, k, contact, initial)
    else:
        cells, face_heats = dg_solution(time, k, contact)
    exact = torch.exp(-RATE*time[:, None, None])*initial
    heat_x = torch.zeros_like(flux_x)
    heat_y = torch.zeros_like(flux_y)
    max_x = max_y = max_contact = max_balance = 0.
    for step, (hx, hy) in zip(range(len(time)-1), face_heats, strict=True):
        if not (torch.isfinite(hx).all() and torch.isfinite(hy).all()):
            raise ArithmeticError(f"nonfinite {solver} face heat at step {step+1}")
        storage = dx*dy*k*(cells[step+1]-cells[step])
        balance = storage + hx.diff(dim=0) + hy.diff(dim=1)
        max_balance = max(max_balance, float(balance.abs().max()))
        heat_x += hx/dy
        heat_y += hy/dx
        integral = -math.expm1(-RATE*float(time[step+1]))/RATE
        error_x = (heat_x-integral*flux_x).abs()
        max_x = max(max_x, float(error_x.max()))
        max_y = max(max_y, float((heat_y-integral*flux_y).abs().max()))
        max_contact = max(max_contact, float(error_x[nx//2].max()))
    return dict(nx=nx, ny=ny, temperature_error_K=float((cells-exact).abs().max()),
                x_face_heat_error_J_m2=max_x, y_face_heat_error_J_m2=max_y,
                contact_heat_error_J_m2=max_contact, cell_balance_residual_J=max_balance)


def refinement(solver):
    rows = []
    metrics = ("temperature_error_K", "x_face_heat_error_J_m2", "y_face_heat_error_J_m2",
               "contact_heat_error_J_m2")
    for n in (8, 16, 32, 64):
        row = measure(n, solver)
        orders = {key: math.log2(rows[-1][key]/row[key]) for key in metrics} if rows else {}
        row["passed"] = (row["cell_balance_residual_J"] < 1e-12 and
                         all(math.isfinite(row[key]) for key in metrics) and
                         all(order > 1.5 for order in orders.values()))
        if n == 64:
            row["passed"] &= row["temperature_error_K"] < 3e-4 and max(row[key] for key in metrics[1:]) < 5e-5
        row["orders"] = orders
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-fvm", action="store_true", help="run the same continuum checks with TensorFVM")
    args = parser.parse_args()
    sources = [__file__, poisson_2d_bc.__file__, transient_diffusion_2d.__file__]
    path = "../TensorDG"
    rows = refinement("DG")
    if args.with_fvm:
        from tensorfvm.cht import energy
        rows = [dict(solver="DG", **row) for row in rows]
        rows.extend(dict(solver="FVM", **row) for row in refinement("FVM"))
        sources.append(energy.__file__)
        path += ":../TensorFVM/src"
    passed = all(row["passed"] for row in rows)
    print(json.dumps(dict(passed=passed, runs=rows, contact_resistance_m2_K_W=RESISTANCE,
                          sources=[provenance(f) for f in sources],
                          command=f"PYTHONPATH={path} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/dg_transverse_contact_decay.py" + (" --with-fvm" if args.with_fvm else "")),
                     indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
