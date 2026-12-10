"""Unbounded (free-space) potential-flow BEM for added-mass verification.

This module implements a 3-D constant-strength source-panel boundary element
method for the *unbounded* inviscid potential-flow problem (no free surface,
no gravity).  It is the solver behind the ``TP-ICE-FLUID-ADDED-SPH``
benchmark, which verifies the frequency-independent (radiation) added mass of
a heaving rigid sphere against the Lamb (1932) closed form

    A_added = (2/3) * pi * rho * R**3.

Formulation
-----------
The velocity potential ``phi`` satisfies Laplace's equation in the fluid
domain (unbounded), the Neumann condition

    dphi/dn = v_n = n_z            (unit heave velocity, u = grad phi)

on the body surface ``S``, and ``phi -> 0`` at infinity.  The free-space
Green function is the Rankine source

    G(x, xi) = -1 / (4 pi |x - xi|),

and the potential is represented by a source distribution

    phi(x) = int_S sigma(xi) G(x, xi) dS_xi.

Taking the normal derivative on ``S`` gives the BEM system

    sum_j sigma_j H_ij = n_z(x_i),

with influence coefficients

    H_ij = int_{panel_j} dG(x_i, xi)/d n_i dS_xi.

For ``i != j`` the off-diagonal coefficients are integrated with a Gauss
quadrature over the (flat) panel; the diagonal coefficient is the solid-angle
term ``H_ii = 1/2`` for a flat panel.  The surface potential is

    phi(x_i) = sum_j sigma_j G_ij A_j,

with the off-diagonal ``G_ij`` integrated by the same quadrature and the
self-term approximated by the circular-panel value ``G_ii ~ -r_eff/2`` with
``r_eff = sqrt(A_i / pi)``.  The added mass follows from

    A_added = -rho int_S phi n_z dS  =  -rho sum_i phi_i n_z,i A_i.

Evidence level
--------------
REAL: free-space Green function, panel-integrated influence coefficients,
      added-mass surface integral.
APPROXIMATE: constant-strength source panels (O(h) discretisation),
             circular-panel self-term for the surface potential.
NOT MODELLED: free surface, viscosity, forward speed, finite-frequency
              radiation (the sphere added mass is frequency-independent in
              an unbounded fluid, so omega does not enter the result).

References
----------
- Lamb, H. (1932) *Hydrodynamics*, 6th ed., Cambridge Univ. Press, Sec. 6
  (motion of a sphere): A = (2/3) pi rho R^3.
- Newman, J.N. (1977) *Marine Hydrodynamics*, MIT Press, Ch. 4 (BEM).
"""

from .sphere import (
    sphere_mesh,
    sphere_added_mass,
    sphere_radiation_solve,
    lamb_added_mass,
)

__all__ = [
    "sphere_mesh",
    "sphere_added_mass",
    "sphere_radiation_solve",
    "lamb_added_mass",
]
