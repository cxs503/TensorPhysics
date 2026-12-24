"""3-D cohesive interface elements and delamination benchmarks (P364W3-N01).

Campaign node **P364W3-N01** (FEM 3-D cohesive elements + mixed-mode B-K
fracture).  Provides:

* :mod:`~tensorphysics.cohesive_3d.interface3d` -- the zero-thickness 3-D
  cohesive interface element (4-node quadrilateral surface in 3-D, 2x2 Gauss
  quadrature) with a bilinear traction-separation law and the
  Benzeggagh-Kenane (B-K) mixed-mode criterion for mode I / II / III;
* :mod:`~tensorphysics.cohesive_3d.dcb` -- Double Cantilever Beam (pure
  mode I) benchmark with the simple-beam-theory analytical anchor;
* :mod:`~tensorphysics.cohesive_3d.enf` -- End-Notched Flexure (pure
  mode II) benchmark;
* :mod:`~tensorphysics.cohesive_3d.mmb` -- Mixed-Mode Bending (B-K
  mixed-mode) benchmark with a tunable lever arm;
* :mod:`~tensorphysics.cohesive_3d.benchmark` -- the machine-checkable
  acceptance driver (C1..C5) returning a JSON payload.

The three benchmarks share one cohesive-zone beam kernel: the delamination
front is advanced by the energy-release-rate criterion ``G >= G_c(psi)`` and
the load-displacement curve is integrated from the beam compliance, so the
peak loads are directly comparable with the closed-form anchors and with the
literature (Ast et al. 2020, Composites Science and Technology).
"""

from .interface3d import (
    Cohesive3DModel,
    Cohesive3DProperties,
    Cohesive3DState,
    CohesiveInterface3D,
    compute_mode_mixity,
)
from .dcb import (
    DCBBenchmark,
    dcb_analytical,
    dcb_peak_load,
    simulate_dcb,
)
from .enf import (
    ENFBenchmark,
    enf_analytical,
    enf_peak_load,
    simulate_enf,
)
from .mmb import (
    MMBBenchmark,
    mmb_mode_mixity,
    mmb_peak_load,
    simulate_mmb,
)
from .benchmark import (
    CohesiveBenchmarkReport,
    run_cohesive_benchmarks,
)

__all__ = [
    "Cohesive3DModel",
    "Cohesive3DProperties",
    "Cohesive3DState",
    "CohesiveInterface3D",
    "compute_mode_mixity",
    "DCBBenchmark",
    "dcb_analytical",
    "dcb_peak_load",
    "simulate_dcb",
    "ENFBenchmark",
    "enf_analytical",
    "enf_peak_load",
    "simulate_enf",
    "MMBBenchmark",
    "mmb_mode_mixity",
    "mmb_peak_load",
    "simulate_mmb",
    "CohesiveBenchmarkReport",
    "run_cohesive_benchmarks",
]
