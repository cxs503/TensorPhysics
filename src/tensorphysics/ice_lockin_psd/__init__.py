"""Ice-induced vibration dual verification surface (campaign node p473w3-N01).

Two merged physics faces, both machine-adjudicable from internal closed forms
and identities (no external experimental data required for the core criteria):

Part A -- frequency lock-in with a Strouhal anchor
--------------------------------------------------
``strouhal``
    Strouhal identity ``St = f D / V`` verified by integrating a van-der-Pol
    wake oscillator whose natural frequency is set from the target
    ``St = 0.2`` and re-extracting the shedding frequency with an FFT.
``lockin``
    Forced van-der-Pol amplitude equation (harmonic balance), the
    saddle-node (fold) bifurcation that bounds the lock-in band, and the
    magnification / lock-in predicates.
``energy``
    Steady-state power balance: input power from the periodic force equals
    the dissipated power (linear + nonlinear damping).
``modal_lockin``
    Multi-modal superposition with an orthogonality (cross-term energy) check
    and the far-detuning quasi-static degeneration check.

Part B -- continuous ice-breaking hull vibration PSD (DEM -> FEM)
------------------------------------------------------------------
``dem_ice``
    Minimal 2-D discrete-element ice field: advected floes with Hertzian
    contact against a flat hull wall, producing a contact-force time history
    with spatial distribution.
``projection``
    Projection of the DEM contact force onto plate nodes via shape functions.
``fem_vibration``
    Simply-supported plate FEM (classical) with Newmark-beta time integration
    and Rayleigh damping, driven by the projected nodal forces.
``psd``
    Welch one-sided PSD and the Parseval (PSD integral = time variance) check.
``uikku``
    MT Uikku anchor: the in-repo Uikku asset is an ice-*resistance* series
    (Hu & Zhou 2016), not an acceleration-PSD record, so the spectral-shape
    criterion C4 is declared WITHHELD (no experimental PSD available).

The package depends on NumPy/SciPy only and is deliberately not imported from
``tensorphysics/__init__.py`` so the core package keeps its dependency-free
import surface.
"""

from __future__ import annotations

__all__ = [
    "strouhal",
    "lockin",
    "energy",
    "modal_lockin",
    "dem_ice",
    "projection",
    "fem_vibration",
    "psd",
    "uikku",
    "case",
]
