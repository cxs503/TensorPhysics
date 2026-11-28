"""Verify DG, FVM, LBM, SPH, FEM and DEM heat transfer for a decaying mode with counterflow across a contact."""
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


def dem_solution(time, k, contact, initial):
    from tensordem.thermal import transient_lattice_temperatures

    nx, ny = k.shape
    dx, dy = 1/nx, 1/ny
    # Unit depth. End links connect each boundary reservoir to a particle
    # half a column away. The contact adds areal resistance/area to its link.
    rx = k.new_empty(nx+1, ny)
    rx[0], rx[-1] = .5*dx/(dy*k[0]), .5*dx/(dy*k[-1])
    rx[1:-1] = (.5*dx*(1/k[:-1]+1/k[1:]) + contact)/dy
    ry = dy/(dx*torch.cat((k[:1], k, k[-1:]))[:, :-1])
    padded = torch.nn.functional.pad(initial, (0, 0, 1, 1))
    capacity = torch.nn.functional.pad(k*dx*dy, (0, 0, 1, 1))
    states, heat = transient_lattice_temperatures((rx, ry), capacity, time, padded, return_link_heat=True)
    hx = torch.from_numpy(heat["x"])
    hy = torch.nn.functional.pad(torch.from_numpy(heat["y"][:, 1:-1]), (1, 1))
    return torch.from_numpy(states[:, 1:-1]), zip(hx, hy)


def lbm_solution(time, nx, substep_factor):
    from tensorlbm import thermal_common as lbm

    # Use square lattice cells and combine adjacent y rows for comparison
    # with the shared rectangular reporting grid.
    dx = 1/nx
    edges = torch.linspace(0, 1, nx+1, dtype=time.dtype)
    centers = (edges[:-1]+edges[1:])/2
    transverse = torch.sin(TRANSVERSE*edges).diff()/(TRANSVERSE*dx)
    axial = axial_mode(centers)*math.sin(AXIAL*dx/2)/(AXIAL*dx/2)
    field = (transverse[:, None]*axial)[None, ...]
    capacity = torch.where(centers < .5, torch.ones_like(centers), 4.)
    zero = torch.zeros_like(field)
    substeps = substep_factor*math.ceil(8*float(time[1]-time[0])/dx**2)
    dt = float(time[-1]) / ((len(time)-1)*substeps)
    units = dict(dt=dt, spacing=dx)
    # Both materials have unit diffusivity. Initialize one-sided cell-mean
    # gradients to avoid differencing the temperature jump at the contact.
    tau = .5+4*dt/dx**2
    gx = torch.where(centers < .5, AXIAL*torch.cos(AXIAL*centers),
                     .25*AXIAL*torch.cos(AXIAL*(1-centers))) * math.sin(AXIAL*dx/2)/(AXIAL*dx/2)
    gy = torch.cos(TRANSVERSE*edges).diff()/dx
    gradient = torch.stack(((transverse[:, None]*gx)[None], (gy[:, None]*axial)[None], zero))
    g = lbm.thermal_gradient_initialization_3d(field, zero, zero, zero, gradient, tau_T=tau, spacing=dx)

    def grouped(value):
        return value[0].reshape(nx//2, 2, nx).mean(1).T

    cells = [grouped(field)]
    face_heats = []
    max_native_balance = 0.
    for _ in range(len(time)-1):
        hx = time.new_zeros(nx+1, nx//2)
        hy = time.new_zeros(nx, nx//2+1)
        for _ in range(substeps):
            post = lbm.thermal_collide_bgk_3d(g, field, zero, zero, zero, tau)
            g, _ = lbm.thermal_contact_plane_3d(lbm.thermal_stream_3d(post), "x", nx//2, RESISTANCE,
                                                volumetric_heat_capacity=(1., 4.), **units)
            g, (west, east) = lbm.thermal_temperature_wall_pair_3d(
                g, "x", (0., 0.), volumetric_heat_capacity=(1., 4.), **units)
            g = lbm.thermal_flux_wall_pair_3d(g, "y", (0., 0.), **units)
            fx, fy, _ = lbm.thermal_link_fluxes_3d(post, streamed=g, volumetric_heat_capacity=capacity, **units)
            x_faces = torch.cat((west[..., None], fx, -east[..., None]), dim=-1)[0]
            hx += dt*dx*x_faces.reshape(nx//2, 2, nx+1).sum(1).T
            y_faces = torch.nn.functional.pad(fy[0], (0, 0, 1, 1))  # prescribed zero inward heat
            hy += dt*dx*y_faces[::2].T
            updated = lbm.thermal_macroscopic_3d(g)
            storage = capacity*dx**2*(updated-field)[0]
            residual = storage + dt*dx*(x_faces.diff(dim=1)+y_faces.diff(dim=0))
            max_native_balance = max(max_native_balance, float(residual.abs().max()))
            field = updated
        cells.append(grouped(field))
        face_heats.append((hx, hy))
    return torch.stack(cells), face_heats, dict(lattice_nx=nx, lattice_ny=nx, substeps_per_output=substeps,
                                               relaxation_time=tau, native_cell_balance_J=max_native_balance)


def half_contact_heats(row_heat):
    # Unit depth and a one-metre contact. Integrate signed density over each half.
    lower, upper = row_heat.reshape(2, -1).sum(dim=1) / row_heat.numel()
    return torch.stack((lower, upper))


def counterflow_audit(time, half_heats):
    measured = torch.stack(half_heats)
    # Integral of cos(pi*y) is +1/pi below the midpoint and -1/pi above.
    flux0 = -AXIAL*math.cos(AXIAL/2)
    exact = (-torch.expm1(-RATE*time[1:])/RATE)[:, None] * (flux0/TRANSVERSE) * time.new_tensor([1., -1.])
    error = (measured-exact).abs().amax(dim=0)
    return dict(final_lower_upper_J=measured[-1].tolist(), exact_final_lower_upper_J=exact[-1].tolist(),
                max_half_heat_error_J=float(error.max()), max_net_heat_J=float(measured.sum(dim=1).abs().max()),
                max_relative_to_final_heat=float((error/exact[-1].abs()).max()),
                correct_directions=bool(((measured[:, 0] > 0) & (measured[:, 1] < 0)).all()))


def sph_contact(time, k, contact, initial, axial_mean, contact_flux):
    from tensorsph import heat_conduction_2d as sph

    nx, ny = initial.shape
    dx = 1/nx
    edges = torch.linspace(0, 1, nx+1, dtype=time.dtype)
    transverse = torch.sin(TRANSVERSE*edges).diff()/(TRANSVERSE*dx)
    physical = transverse[:, None]*axial_mean
    # Even continuation supplies both insulated boundaries on the periodic y stencil.
    field = torch.cat((physical, physical.flip((0,))))
    material = k[:, 0]
    offsets = sph.lattice_offsets(dx, 1.3*dx)
    factor = sph.lattice_diffusion_factor_2d(1.3, dx, mode="moment")
    options = dict(conductivity=material, layered_x=True, contact_resistance_x=contact[:, 0],
                   split_interface_links=True, x_wall_temperatures=(0., 0.), dx=dx)
    substeps = math.ceil(float(time[1])/(.16*dx**2))
    dt = float(time[-1])/((len(time)-1)*substeps)
    heat = time.new_zeros(nx)
    half_heats = []
    max_temperature = max_contact = 0.
    for end in time[1:]:
        for _ in range(substeps):
            rate = sph.stencil_rhs_2d(field, offsets, specific_heat=material, **options)
            midpoint = field + (.5*dt/factor)*rate
            rate = sph.stencil_rhs_2d(midpoint, offsets, specific_heat=material, **options)
            field = field + (dt/factor)*rate
            power = sph.stencil_x_face_power_2d(midpoint, offsets, face=nx//2, power_by_row=True, **options)
            heat += (dt/(factor*dx))*power[:nx]
        half_heats.append(half_contact_heats(heat))
        temperature = field[:nx].reshape(ny, 2, nx).mean(1).T
        exact_temperature = torch.exp(-RATE*end)*initial
        exact_heat = -torch.expm1(-RATE*end)*contact_flux/RATE
        errors = ((temperature-exact_temperature).abs().max(),
                  (heat.reshape(ny, 2).mean(1)-exact_heat).abs().max())
        if not all(torch.isfinite(value) for value in errors):
            raise ArithmeticError("nonfinite SPH temperature or row heat")
        max_temperature = max(max_temperature, float(errors[0]))
        max_contact = max(max_contact, float(errors[1]))
    return dict(nx=nx, ny=ny, particle_nx=nx, particle_ny=nx, substeps_per_output=substeps,
                temperature_error_K=max_temperature, contact_heat_error_J_m2=max_contact,
                counterflow=counterflow_audit(time, half_heats))


def project_linear_mode(grid, mode, fixed_end=None):
    """L2 projection onto continuous line elements, with an optional zero end value."""
    from numpy.polynomial.legendre import leggauss

    points, weights = (grid.new_tensor(v) for v in leggauss(5))
    basis = torch.stack(((1-points)/2, (1+points)/2))
    locations = grid[:-1, None]*basis[0] + grid[1:, None]*basis[1]
    loads = (mode(locations)*weights) @ basis.T * (grid.diff()[:, None]/2)
    rhs = torch.zeros_like(grid)
    rhs[:-1] += loads[:, 0]
    rhs[1:] += loads[:, 1]
    lengths = grid.diff()
    diagonal = torch.zeros_like(grid)
    diagonal[:-1] += lengths/3
    diagonal[1:] += lengths/3
    mass = torch.diag(diagonal) + torch.diag(lengths/6, 1) + torch.diag(lengths/6, -1)
    if fixed_end is not None:
        mass[fixed_end] = 0.
        mass[fixed_end, fixed_end] = 1.
        rhs[fixed_end] = 0.
    return torch.linalg.solve(mass, rhs)


def fem_contact(time, x, y, k, initial, contact_flux):
    from tensorfem import thermal

    nx, ny = initial.shape
    mid = nx//2
    # Each interface trace has its own nodal values at identical coordinates.
    columns = torch.cat((x[:mid+1], x[mid:]))
    nodes = torch.cartesian_prod(columns, y)
    ids = torch.arange(len(nodes)).reshape(nx+2, ny+1)
    lo = torch.cat((ids[:mid], ids[mid+1:-1]))
    hi = torch.cat((ids[1:mid+1], ids[mid+2:]))
    elements = torch.stack((lo[:, :-1], hi[:, :-1], hi[:, 1:], lo[:, 1:]), dim=-1).reshape(-1, 4)
    pairs = ids[mid:mid+2].unfold(1, 2, 1).transpose(0, 1)
    fixed = ids[[0, -1]].flatten()
    model = thermal.ThermalModel(nodes, elements, k.flatten(), 1., k.flatten(), fixed,
                                 time.new_zeros(len(fixed)), element_type="q4", contact_edge_pairs=pairs,
                                 contact_edge_conductance=y.diff()/RESISTANCE)
    # The Q4 mass projection separates on this rectangular, tensor-product mesh.
    axial = torch.cat((project_linear_mode(x[:mid+1], lambda z: torch.sin(AXIAL*z), 0),
                       project_linear_mode(x[mid:], lambda z: -.25*torch.sin(AXIAL*(1-z)), -1)))
    nodal = axial[:, None]*project_linear_mode(y, lambda z: torch.cos(TRANSVERSE*z))
    result = thermal.solve_transient_thermal(model, time, nodal.flatten(), theta=.5, sparse=True)
    # The average of the four corner temperatures exactly integrates a Q4 on a rectangle.
    cells = result.temperature[:, elements].mean(dim=-1).reshape(len(time), nx, ny)
    exact = torch.exp(-RATE*time[:, None, None])*initial
    heat = thermal.thermal_contact_edge_heat_steps(model, result).cumsum(dim=0)/y.diff()
    exact_heat = (-torch.expm1(-RATE*time[1:, None])/RATE)*contact_flux
    return dict(nx=nx, ny=ny, temperature_error_K=float((cells-exact).abs().max()),
                contact_heat_error_J_m2=float((heat-exact_heat).abs().max()),
                counterflow=counterflow_audit(time, [half_contact_heats(row) for row in heat]))


def measure(nx, solver="DG", substep_factor=2):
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
    if solver == "FEM":
        return fem_contact(time, x, y, k, initial, flux_x[nx//2])
    if solver == "SPH":
        return sph_contact(time, k, contact, initial, axial_mean, flux_x[nx//2])
    diagnostics = {}
    if solver == "LBM":
        cells, face_heats, diagnostics = lbm_solution(time, nx, substep_factor)
    elif solver == "DEM":
        cells, face_heats = dem_solution(time, k, contact, initial)
    elif solver == "FVM":
        cells, face_heats = fvm_solution(time, k, contact, initial)
    else:
        cells, face_heats = dg_solution(time, k, contact)
    exact = torch.exp(-RATE*time[:, None, None])*initial
    heat_x = torch.zeros_like(flux_x)
    heat_y = torch.zeros_like(flux_y)
    half_heats = []
    max_x = max_y = max_contact = max_balance = 0.
    for step, (hx, hy) in zip(range(len(time)-1), face_heats, strict=True):
        if not (torch.isfinite(hx).all() and torch.isfinite(hy).all()):
            raise ArithmeticError(f"nonfinite {solver} face heat at step {step+1}")
        storage = dx*dy*k*(cells[step+1]-cells[step])
        balance = storage + hx.diff(dim=0) + hy.diff(dim=1)
        max_balance = max(max_balance, float(balance.abs().max()))
        heat_x += hx/dy
        heat_y += hy/dx
        half_heats.append(half_contact_heats(heat_x[nx//2]))
        integral = -math.expm1(-RATE*float(time[step+1]))/RATE
        error_x = (heat_x-integral*flux_x).abs()
        max_x = max(max_x, float(error_x.max()))
        max_y = max(max_y, float((heat_y-integral*flux_y).abs().max()))
        max_contact = max(max_contact, float(error_x[nx//2].max()))
    return dict(nx=nx, ny=ny, temperature_error_K=float((cells-exact).abs().max()),
                x_face_heat_error_J_m2=max_x, y_face_heat_error_J_m2=max_y,
                contact_heat_error_J_m2=max_contact, cell_balance_residual_J=max_balance,
                counterflow=counterflow_audit(time, half_heats), **diagnostics)


def refinement(solver, substep_factor=2):
    rows = []
    metrics = ("temperature_error_K", "x_face_heat_error_J_m2", "y_face_heat_error_J_m2",
               "contact_heat_error_J_m2")
    grids = (8, 16, 32, 64, 128) if solver in ("SPH", "FEM") else (8, 16, 32, 64)
    if solver in ("SPH", "FEM"):
        metrics = ("temperature_error_K", "contact_heat_error_J_m2")
    for n in grids:
        row = measure(n, solver, substep_factor)
        orders = {key: math.log2(rows[-1][key]/row[key]) for key in metrics} if rows else {}
        row["passed"] = (all(math.isfinite(row[key]) for key in metrics) and
                         all(order > 1.5 for order in orders.values()))
        counterflow = row["counterflow"]
        row["passed"] &= counterflow["correct_directions"] and counterflow["max_net_heat_J"] < 1e-12
        if rows:
            row["passed"] &= counterflow["max_half_heat_error_J"] < rows[-1]["counterflow"]["max_half_heat_error_J"]/2.5
        if solver not in ("SPH", "FEM"):
            row["passed"] &= row["cell_balance_residual_J"] < 1e-12
        if solver == "LBM":
            row["passed"] &= row["native_cell_balance_J"] < 1e-12
        target_met = row["temperature_error_K"] < 3e-4 and max(row[key] for key in metrics[1:]) < 5e-5
        if solver in ("SPH", "FEM"):
            row["meets_temperature_and_contact_targets"] = target_met
        if n == grids[-1]:
            row["passed"] &= target_met and counterflow["max_relative_to_final_heat"] < .001
        row["orders"] = orders
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-fvm", action="store_true", help="run the same continuum checks with TensorFVM")
    parser.add_argument("--with-lbm", action="store_true", help="include TensorLBM with square lattice cells")
    parser.add_argument("--with-sph", action="store_true", help="verify SPH temperature and row contact heat")
    parser.add_argument("--with-fem", action="store_true", help="verify Q4 cell averages and contact edge heat")
    parser.add_argument("--with-dem", action="store_true", help="include the fixed TensorDEM thermal link network")
    args = parser.parse_args()
    sensitivity = {}
    sources = [__file__, poisson_2d_bc.__file__, transient_diffusion_2d.__file__]
    path = "../TensorDG"
    rows = refinement("DG")
    if args.with_fvm or args.with_lbm or args.with_sph or args.with_fem or args.with_dem:
        rows = [dict(solver="DG", **row) for row in rows]
    if args.with_fvm:
        from tensorfvm.cht import energy
        rows.extend(dict(solver="FVM", **row) for row in refinement("FVM"))
        sources.append(energy.__file__)
        path += ":../TensorFVM/src"
    if args.with_lbm:
        from tensorlbm import thermal_common
        rows.extend(dict(solver="LBM", **row) for row in refinement("LBM"))
        sensitivity["lbm_double_time_step"] = refinement("LBM", substep_factor=1)
        sources.append(thermal_common.__file__)
        path += ":../TensorLBM/src"
    if args.with_sph:
        from tensorsph import heat_conduction_2d
        rows.extend(dict(solver="SPH", **row) for row in refinement("SPH"))
        sources.append(heat_conduction_2d.__file__)
        path += ":../TensorSPH/src"
    if args.with_fem:
        from tensorfem import thermal
        rows.extend(dict(solver="FEM", **row) for row in refinement("FEM"))
        sources.append(thermal.__file__)
        path += ":../TensorFEM/src"
    if args.with_dem:
        from tensordem.thermal import contact_chain
        rows.extend(dict(solver="DEM", **row) for row in refinement("DEM"))
        sources.append(contact_chain.__file__)
        path += ":../TensorDEM/src"
    passed = all(row["passed"] for row in rows)
    print(json.dumps(dict(passed=passed, runs=rows, contact_resistance_m2_K_W=RESISTANCE, **sensitivity,
                          sources=[provenance(f) for f in sources],
                          command=f"PYTHONPATH={path} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/dg_transverse_contact_decay.py" + (" --with-fvm" if args.with_fvm else "") + (" --with-lbm" if args.with_lbm else "") + (" --with-sph" if args.with_sph else "") + (" --with-fem" if args.with_fem else "") + (" --with-dem" if args.with_dem else "")),
                     indent=2, allow_nan=False))
    raise SystemExit(0 if passed else 1)
