"""Cancellation-safe first moment for the standard D2Q9 lattice ordering."""


def momentum_density(f):
    """Return (rho*u_x, rho*u_y) by subtracting opposite populations first.

    Opposite, equal populations cancel exactly before summation, independently
    of BLAS reduction order. No clipping or zeroing of small velocities is used.
    The leading axis follows lattice.C; trailing axes are arbitrary.
    """
    east = f[1] - f[3]
    north = f[2] - f[4]
    northeast = f[5] - f[7]
    northwest = f[6] - f[8]
    return (east + northeast - northwest,
            north + northeast + northwest)
