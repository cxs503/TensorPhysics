"""Transient lattice-unit D2Q9 water hammer in a straight slip-wall duct."""
import numpy as np


def solve_water_hammer(cfg, equilibrium, EX, EY, W, OPP, CS2):
    """Close the downstream boundary, then measure the incident pressure plateau.

    Transverse periodicity represents a uniform slip duct, not a viscous pipe.
    The upstream boundary supplies equilibrium incoming populations. The
    incident plateau is sampled before the wave reaches that boundary.
    """
    if not (cfg.nx >= 16 and cfg.ny >= 1 and cfg.n_steps > cfg.closure_step >= 1):
        raise ValueError('invalid water hammer grid or time window')
    if not (np.isfinite([cfg.tau, cfg.rho, cfg.U_inlet, cfg.U_valve, cfg.c_s]).all()
            and cfg.tau > 0.5 and cfg.rho > 0
            and np.isclose(cfg.c_s, np.sqrt(CS2), rtol=1e-12, atol=0)
            and 0 <= cfg.U_valve <= cfg.U_inlet < np.sqrt(CS2)):
        raise ValueError('invalid lattice parameters or valve velocity')
    rho = np.full((cfg.nx, cfg.ny), cfg.rho, dtype=float)
    ux = np.full_like(rho, cfg.U_inlet)
    uy = np.zeros_like(rho)
    f = equilibrium(rho, ux, uy)
    inlet = f[:, 0, :].copy()
    valve = []
    upstream = []
    for t in range(cfg.n_steps):
        post = f - (f - equilibrium(rho, ux, uy)) / cfg.tau
        nxt = np.empty_like(f)
        for k, (ex, ey) in enumerate(zip(EX, EY)):
            streamed = np.roll(post[k], int(ey), axis=1)
            if ex > 0:
                nxt[k, 1:] = streamed[:-1]
                nxt[k, 0] = inlet[k]
            elif ex < 0:
                nxt[k, :-1] = streamed[1:]
                if t < cfg.closure_step:
                    nxt[k, -1] = inlet[k]
                else:
                    nxt[k, -1] = post[OPP[k], -1] + 6 * W[k] * rho[-1] * ex * cfg.U_valve
            else:
                nxt[k] = streamed
        f = nxt
        rho = f.sum(axis=0)
        if not np.all(np.isfinite(rho) & (rho > 0)):
            raise FloatingPointError('nonphysical water hammer density')
        ux = np.einsum('k,kij->ij', EX, f) / rho
        uy = np.einsum('k,kij->ij', EY, f) / rho
        valve.append(float(CS2 * rho[-1].mean()))
        upstream.append(float(CS2 * rho[0].mean()))
    # No reflected wave is included: even a sound wave travelling at c+U
    # cannot reach the upstream plane during this conservative window.
    transit = (cfg.nx - 1) / (cfg.c_s + cfg.U_inlet)
    start = cfg.closure_step + max(2, int(0.25 * transit))
    stop = min(cfg.n_steps, cfg.closure_step + int(0.75 * transit))
    # Short smoke runs may end before a pressure plateau can be measured.
    dp_ref = cfg.rho * cfg.c_s * (cfg.U_inlet - cfg.U_valve)
    dp = float(np.mean(valve[start:stop]) - np.mean(valve[:cfg.closure_step])) if stop > start else None
    error = (abs(dp - dp_ref) / dp_ref if dp_ref > 0 else abs(dp)) if dp is not None else None
    return {'dp_measured': dp, 'dp_joukowsky': dp_ref, 'error': error,
            'p_history': valve, 'upstream_p_history': upstream,
            'measurement_window': [start, stop] if stop > start else None}
