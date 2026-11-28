"""Verify four-face SIPG heat balances for a decaying mode with counterflow across a contact."""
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


def measure(nx):
    ny = nx//2
    dx, dy = 1/nx, 1/ny
    x = torch.linspace(0, 1, nx+1, dtype=torch.float64)
    y = torch.linspace(0, 1, ny+1, dtype=x.dtype)
    xc, yc = (x[1:]+x[:-1])/2, (y[1:]+y[:-1])/2
    k = torch.where(xc < .5, torch.ones_like(xc), 4.)[:, None].repeat(1, ny)
    contact = x.new_zeros(nx-1, ny)
    contact[nx//2-1] = RESISTANCE
    options = dict(conductivity=k, contact_resistance={"x": contact},
                   bc=dict(left="dirichlet", right="dirichlet", bottom="neumann", top="neumann"))
    time = torch.linspace(0, .03, nx+1, dtype=x.dtype)
    _, _, states, stages = transient_diffusion_2d.solve_transient_diffusion_2d(
        lambda a, b: axial_mode(a)*torch.cos(TRANSVERSE*b), time, ncells=(nx, ny), degree=1,
        capacity=k, method="sdirk2", return_interval_means=True, **options)
    # Exact cell and face averages of each spatial factor.
    axial_mean = axial_mode(xc)*math.sin(AXIAL*dx/2)/(AXIAL*dx/2)
    transverse_mean = torch.sin(TRANSVERSE*y).diff()/(TRANSVERSE*dy)
    initial = axial_mean[:, None]*transverse_mean
    flux_x = -AXIAL*torch.cos(AXIAL*torch.minimum(x, 1-x))[:, None]*transverse_mean
    flux_y = TRANSVERSE*k[:, :1]*axial_mean[:, None]*torch.sin(TRANSVERSE*y)
    cells = states[..., 0, 0]
    exact = torch.exp(-RATE*time[:, None, None])*initial
    heat_x = torch.zeros_like(flux_x)
    heat_y = torch.zeros_like(flux_y)
    max_x = max_y = max_contact = max_balance = 0.
    for step, (dt, stage) in enumerate(zip(time.diff(), stages)):
        px, py = poisson_2d_bc.poisson_face_powers_2d(stage, **options)
        if not (torch.isfinite(px).all() and torch.isfinite(py).all()):
            raise ArithmeticError(f"nonfinite DG face power at step {step+1}")
        storage = dx*dy*k*(cells[step+1]-cells[step])
        balance = storage + dt*(px.diff(dim=0)+py.diff(dim=1))
        max_balance = max(max_balance, float(balance.abs().max()))
        heat_x += dt*px/dy
        heat_y += dt*py/dx
        integral = -math.expm1(-RATE*float(time[step+1]))/RATE
        error_x = (heat_x-integral*flux_x).abs()
        max_x = max(max_x, float(error_x.max()))
        max_y = max(max_y, float((heat_y-integral*flux_y).abs().max()))
        max_contact = max(max_contact, float(error_x[nx//2].max()))
    return dict(nx=nx, ny=ny, temperature_error_K=float((cells-exact).abs().max()),
                x_face_heat_error_J_m2=max_x, y_face_heat_error_J_m2=max_y,
                contact_heat_error_J_m2=max_contact, cell_balance_residual_J=max_balance)


if __name__ == "__main__":
    rows = []
    metrics = ("temperature_error_K", "x_face_heat_error_J_m2", "y_face_heat_error_J_m2",
               "contact_heat_error_J_m2")
    for n in (8, 16, 32, 64):
        row = measure(n)
        orders = {key: math.log2(rows[-1][key]/row[key]) for key in metrics} if rows else {}
        row["passed"] = (row["cell_balance_residual_J"] < 1e-12 and
                         all(math.isfinite(row[key]) for key in metrics) and
                         all(order > 1.5 for order in orders.values()))
        if n == 64:
            row["passed"] &= row["temperature_error_K"] < 3e-4 and max(row[key] for key in metrics[1:]) < 5e-5
        row["orders"] = orders
        rows.append(row)
    passed = all(row["passed"] for row in rows)
    print(json.dumps(dict(passed=passed, runs=rows, contact_resistance_m2_K_W=RESISTANCE,
                          sources=[provenance(f) for f in
                                   (__file__, poisson_2d_bc.__file__, transient_diffusion_2d.__file__)],
                          command="PYTHONPATH=../TensorDG OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/dg_transverse_contact_decay.py"),
                     indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
