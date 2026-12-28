"""
Warping stress and bimoment calculations for thin-walled sections.

Implements:
- Sectorial coordinate computation (open and closed sections)
- Bredt normalization for closed sections
- Vlasov constrained torsion ODE solution (numerical BVP)
- Warping stress: σ_ω = B * ω̄ / I_ω
- Bimoment decay along beam length
"""

import numpy as np
from typing import Tuple, List, Optional, Callable
from scipy.integrate import solve_bvp, quad


def sectorial_coordinate_open(
    segments: List[Tuple[float, float, float, float]],
    shear_center: Optional[Tuple[float, float]] = None,
    n_points_per_segment: int = 50
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute sectorial coordinate ω(s) for an open thin-walled section.

    ω(s) = ∫₀ˢ r(ξ) dξ
    where r is the perpendicular distance from the shear center to the tangent.

    Parameters
    ----------
    segments : list of (x1, y1, x2, y2)
        Segment endpoints defining the open cross-section.
    shear_center : (sc_x, sc_y), optional
        Shear center coordinates. If None, assumes centroid.
    n_points_per_segment : int
        Discretization points per segment.

    Returns
    -------
    s : ndarray
        Cumulative arc length.
    omega : ndarray
        Sectorial coordinate values.
    omega_mean : float
        Mean sectorial coordinate (for normalization).
    """
    if shear_center is None:
        total_length = 0.0
        cx, cy = 0.0, 0.0
        for x1, y1, x2, y2 in segments:
            L = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            cx += L * (x1 + x2) / 2
            cy += L * (y1 + y2) / 2
            total_length += L
        if total_length > 0:
            shear_center = (cx / total_length, cy / total_length)
        else:
            shear_center = (0.0, 0.0)

    sc_x, sc_y = shear_center

    s_list = [0.0]
    omega_list = [0.0]
    omega = 0.0

    for x1, y1, x2, y2 in segments:
        L = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if L == 0:
            continue

        dx, dy = (x2 - x1) / L, (y2 - y1) / L
        r_start = (x1 - sc_x) * dy - (y1 - sc_y) * dx
        r = r_start

        s_points = np.linspace(0, L, n_points_per_segment)
        omega_points = omega + r * s_points

        s_list.extend(s_points[1:] + s_list[-1])
        omega_list.extend(omega_points[1:])
        omega = omega + r * L

    s = np.array(s_list)
    omega = np.array(omega_list)
    omega_mean = np.mean(omega)

    return s, omega, omega_mean


def sectorial_coordinate_closed(
    B: float, H: float, t_w: float, t_f: float,
    n_points_per_side: int = 50
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute normalized sectorial coordinate ω̄ for a single-cell rectangular box.

    For closed sections, the sectorial coordinate must satisfy:
    ∮ ω̄ ds = 0  (normalization condition)

    Parameters
    ----------
    B : float
        Outer width [m].
    H : float
        Outer height [m].
    t_w : float
        Web thickness [m].
    t_f : float
        Flange thickness [m].
    n_points_per_side : int
        Discretization points per side.

    Returns
    -------
    s : ndarray
        Cumulative arc length around the perimeter.
    omega_bar : ndarray
        Normalized sectorial coordinate.
    A_m : float
        Enclosed area by median line.
    """
    b_m = B - t_w
    h_m = H - t_f
    A_m = b_m * h_m

    sc_x, sc_y = B / 2, H / 2

    x_start = t_w / 2
    y_start = t_f / 2

    segments = [
        (x_start, y_start, B - x_start, y_start),
        (B - x_start, y_start, B - x_start, H - y_start),
        (B - x_start, H - y_start, x_start, H - y_start),
        (x_start, H - y_start, x_start, y_start),
    ]

    s_list = [0.0]
    omega_list = [0.0]
    omega = 0.0

    for x1, y1, x2, y2 in segments:
        L = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if L == 0:
            continue

        dx, dy = (x2 - x1) / L, (y2 - y1) / L
        r = (x1 - sc_x) * dy - (y1 - sc_y) * dx

        s_points = np.linspace(0, L, n_points_per_side)
        omega_points = omega + r * s_points

        s_list.extend(s_points[1:] + s_list[-1])
        omega_list.extend(omega_points[1:])
        omega = omega + r * L

    s = np.array(s_list)
    omega_raw = np.array(omega_list)

    omega_mean = np.mean(omega_raw)
    omega_bar = omega_raw - omega_mean

    return s, omega_bar, A_m


def vlasov_ode_solution(
    L: float,
    E: float,
    G: float,
    Iw: float,
    J: float,
    boundary_condition: str = "fixed-free",
    applied_torque: Optional[float] = None,
    applied_bimoment_end: Optional[float] = None,
    n_points: int = 100,
    *,
    fixed_mesh_intervals: Optional[int] = None,
    solver_tolerance: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the Vlasov constrained torsion ODE numerically using BVP solver:

    E*I_ω * θ'''' - G*J * θ'' = m_t(x)

    For the homogeneous case (m_t = 0):
    θ'''' - λ² * θ'' = 0, where λ² = G*J / (E*I_ω)

    State vector: y = [θ, θ', θ'', θ''']^T
    ODE: y' = [y1, y2, y3, λ²*y2]^T

    Parameters
    ----------
    L : float
        Beam length [m].
    E : float
        Young's modulus [Pa].
    G : float
        Shear modulus [Pa].
    Iw : float
        Warping constant [m^6].
    J : float
        Saint-Venant torsion constant [m^4].
    boundary_condition : str
        "fixed-free": fixed at x=0, free at x=L
        "free-fixed": free at x=0, fixed at x=L
        "fixed-fixed": fixed at both ends
        "free-free": free at both ends (rigid body modes possible)
    applied_torque : float, optional
        Applied torque at free end [N·m].
    applied_bimoment_end : float, optional
        Applied bimoment at the free end [N·m²].
        For "fixed-free": B0 at x=L, solution B(x) = B0*cosh(λx)/cosh(λL)
        For "free-fixed": B0 at x=0, solution B(x) = B0*cosh(λ(L-x))/cosh(λL)
    n_points : int
        Number of output points (not solver mesh resolution).
    fixed_mesh_intervals : int, optional
        Number of uniform collocation intervals; disables adaptive refinement.
        Intended for spatial convergence studies. Failure raises rather than
        silently switching to another method. Default keeps adaptive solving.
    solver_tolerance : float, optional
        Explicit positive finite residual tolerance. Defaults are unchanged.

    Returns
    -------
    x : ndarray
        Position along beam [m].
    theta : ndarray
        Twist angle [rad].
    theta_prime : ndarray
        Rate of twist (warping) [rad/m].
    bimoment : ndarray
        Bimoment B = -E*I_ω * θ'' [N·m²].
    """
    if Iw <= 0:
        x = np.linspace(0, L, n_points)
        if applied_torque is not None:
            theta = applied_torque * x / (G * J)
        else:
            theta = np.zeros_like(x)
        return x, theta, np.zeros_like(x), np.zeros_like(x)

    lam_sq = G * J / (E * Iw)
    lam = np.sqrt(lam_sq)

    # Define ODE system
    def ode(x, y):
        # y = [theta, theta_prime, theta_double_prime, theta_triple_prime]
        dydx = np.zeros_like(y)
        dydx[0] = y[1]
        dydx[1] = y[2]
        dydx[2] = y[3]
        dydx[3] = lam_sq * y[2]
        return dydx

    # Define boundary conditions
    def bc(ya, yb):
        # ya = y at x=0, yb = y at x=L
        res = np.zeros(4)
        if boundary_condition == "fixed-free":
            # Fixed at x=0: theta(0)=0, theta'(0)=0
            res[0] = ya[0]
            res[1] = ya[1]
            # Natural free-end condition: GJ*theta'(L) - EIw*theta'''(L) = T.
            torque = 0.0 if applied_torque is None else applied_torque
            res[2] = yb[3] - lam_sq * yb[1] + torque / (E * Iw)
            # Bimoment at free end: B(L) = -EIw*theta''(L) = B0
            # => theta''(L) = -B0 / (EIw)
            if applied_bimoment_end is not None:
                res[3] = yb[2] + applied_bimoment_end / (E * Iw)
            else:
                res[3] = yb[2]  # B(L) = 0
        elif boundary_condition == "free-fixed":
            # Free at x=0: Torque T(0)=0 => theta'''(0) = lam_sq * theta'(0)
            res[0] = ya[3] - lam_sq * ya[1]
            # Bimoment at free end x=0: B(0) = -EIw*theta''(0) = B0
            # => theta''(0) = -B0 / (EIw)
            if applied_bimoment_end is not None:
                res[1] = ya[2] + applied_bimoment_end / (E * Iw)
            else:
                res[1] = ya[2]  # B(0) = 0
            # Fixed at x=L: theta(L)=0, theta'(L)=0
            res[2] = yb[0]
            res[3] = yb[1]
        elif boundary_condition == "fixed-fixed":
            res[0] = ya[0]
            res[1] = ya[1]
            res[2] = yb[0]
            res[3] = yb[1]
        elif boundary_condition == "free-free":
            # Simply supported or free-free requires careful handling
            # For now, default to zero
            res[0] = ya[0]
            res[1] = ya[1]
            res[2] = yb[0]
            res[3] = yb[1]
        else:
            raise ValueError(f"Unknown boundary condition: {boundary_condition}")
        return res

    # Initial mesh and guess. Output sampling is independent of collocation.
    if fixed_mesh_intervals is not None and (
        not isinstance(fixed_mesh_intervals, (int, np.integer))
        or isinstance(fixed_mesh_intervals, (bool, np.bool_))
        or fixed_mesh_intervals < 1
    ):
        raise ValueError("fixed_mesh_intervals must be a positive integer")
    if solver_tolerance is not None and (
        not np.isfinite(solver_tolerance) or solver_tolerance <= 0
    ):
        raise ValueError("solver_tolerance must be positive and finite")
    mesh_points = 20 if fixed_mesh_intervals is None else fixed_mesh_intervals + 1
    max_nodes = 500 if fixed_mesh_intervals is None else mesh_points
    x_mesh = np.linspace(0, L, mesh_points)
    y_guess = np.zeros((4, x_mesh.size))
    # Initial guess: linear twist for torque, or zero
    if applied_bimoment_end is not None:
        if boundary_condition == "free-fixed":
            y_guess[2] = -applied_bimoment_end / (E * Iw)  # Constant curvature guess at x=0
        else:
            y_guess[2] = -applied_bimoment_end / (E * Iw)  # Constant curvature guess

    # Solve BVP
    tol = 1e-6 if boundary_condition == "fixed-free" else 1e-3
    if solver_tolerance is not None:
        tol = solver_tolerance
    sol = solve_bvp(ode, bc, x_mesh, y_guess, max_nodes=max_nodes, verbose=0, tol=tol)

    if not sol.success:
        if fixed_mesh_intervals is not None or solver_tolerance is not None:
            raise RuntimeError(f"Vlasov requested BVP discretization did not converge: {sol.message}")
        if boundary_condition == "fixed-free" and applied_torque not in (None, 0):
            # The legacy fallback does not implement the clamped-warping
            # combined end-load problem. Do not return false evidence.
            raise RuntimeError(f"Vlasov fixed-free torque BVP did not converge: {sol.message}")
        # Fallback to analytical if numerical fails
        return _vlasov_analytical(L, E, G, Iw, J, boundary_condition, applied_torque, applied_bimoment_end, n_points)

    x = np.linspace(0, L, n_points)
    y_sol = sol.sol(x)
    theta = y_sol[0]
    theta_prime = y_sol[1]
    theta_double_prime = y_sol[2]
    bimoment = -E * Iw * theta_double_prime

    return x, theta, theta_prime, bimoment


def _vlasov_analytical(
    L: float,
    E: float,
    G: float,
    Iw: float,
    J: float,
    boundary_condition: str,
    applied_torque: Optional[float],
    applied_bimoment_end: Optional[float],
    n_points: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fallback analytical solution for Vlasov ODE."""
    lam_sq = G * J / (E * Iw)
    lam = np.sqrt(lam_sq)
    x = np.linspace(0, L, n_points)

    if boundary_condition == "fixed-free":
        if applied_bimoment_end is not None and applied_bimoment_end != 0:
            B0 = applied_bimoment_end
            # Correct physical solution for fixed-free with B0 at free end:
            # B(x) = B0 * cosh(lambda*x) / cosh(lambda*L)
            # theta'' = -B/(EIw)
            theta_double_prime = -(B0 / (E * Iw)) * np.cosh(lam * x) / np.cosh(lam * L)
            # Integrate twice with theta(0)=0, theta'(0)=0
            theta_prime = np.cumsum(theta_double_prime) * (L / (n_points - 1))
            theta = np.cumsum(theta_prime) * (L / (n_points - 1))
            bimoment = E * Iw * theta_double_prime
        elif applied_torque is not None and applied_torque != 0:
            T = applied_torque
            theta = (T / (G * J)) * (x - np.sinh(lam * x) / (lam * np.cosh(lam * L)))
            theta_prime = np.gradient(theta, x)
            theta_double_prime = np.gradient(theta_prime, x)
            bimoment = E * Iw * theta_double_prime
        else:
            theta = np.zeros_like(x)
            theta_prime = np.zeros_like(x)
            bimoment = np.zeros_like(x)
    elif boundary_condition == "free-fixed":
        if applied_bimoment_end is not None and applied_bimoment_end != 0:
            B0 = applied_bimoment_end
            # Correct physical solution for free-fixed with B0 at x=0:
            # B(x) = B0 * cosh(lambda*(L-x)) / cosh(lambda*L)
            # theta'' = -B/(EIw)
            theta_double_prime = -(B0 / (E * Iw)) * np.cosh(lam * (L - x)) / np.cosh(lam * L)
            # Integrate twice with theta(L)=0, theta'(L)=0 (integrate backwards)
            dx = L / (n_points - 1)
            # Reverse x for integration from L to 0
            x_rev = x[::-1]
            tdp_rev = theta_double_prime[::-1]
            tp_rev = np.cumsum(tdp_rev) * dx
            th_rev = np.cumsum(tp_rev) * dx
            theta_prime = tp_rev[::-1]
            theta = th_rev[::-1]
            # Apply theta(L)=0, theta'(L)=0
            theta_prime = theta_prime - theta_prime[-1]
            theta = theta - theta[-1]
            bimoment = -E * Iw * theta_double_prime
        else:
            theta = np.zeros_like(x)
            theta_prime = np.zeros_like(x)
            bimoment = np.zeros_like(x)
    else:
        theta = np.zeros_like(x)
        theta_prime = np.zeros_like(x)
        bimoment = np.zeros_like(x)

    return x, theta, theta_prime, bimoment


def bimoment_decay(
    x: np.ndarray,
    B0: float,
    E: float,
    Iw: float,
    G: float,
    J: float,
    L: float
) -> np.ndarray:
    """
    Compute bimoment decay along beam for end bimoment loading.

    Analytical solution for a thin-walled beam with an end bimoment B₀:
    B(x) = B₀ * cosh(λ*(L-x)) / cosh(λ*L)

    This corresponds to a beam fixed at x=L, free at x=0, with B₀ applied
    at the free end x=0. The bimoment decays from B₀ at x=0 to
    B₀/cosh(λL) at x=L.

    Parameters
    ----------
    x : ndarray
        Position array [m].
    B0 : float
        Applied bimoment at x=0 [N·m²].
    E : float
        Young's modulus [Pa].
    Iw : float
        Warping constant [m^6].
    G : float
        Shear modulus [Pa].
    J : float
        Saint-Venant torsion constant [m^4].
    L : float
        Beam length [m].

    Returns
    -------
    B : ndarray
        Bimoment distribution [N·m²].
    """
    if Iw <= 0:
        return np.zeros_like(x)

    lam = np.sqrt(G * J / (E * Iw))

    # B(x) = B₀ * cosh(λ*(L-x)) / cosh(λ*L)
    B = B0 * np.cosh(lam * (L - x)) / np.cosh(lam * L)
    return B


def warping_stress(
    omega_bar: np.ndarray,
    bimoment: float,
    Iw: float
) -> np.ndarray:
    """
    Compute warping normal stress.

    σ_ω = B * ω̄ / I_ω

    Parameters
    ----------
    omega_bar : ndarray
        Normalized sectorial coordinate.
    bimoment : float
        Bimoment [N·m²].
    Iw : float
        Warping constant [m^6].

    Returns
    -------
    sigma_omega : ndarray
        Warping normal stress [Pa].
    """
    if Iw <= 0:
        return np.zeros_like(omega_bar)

    return bimoment * omega_bar / Iw
