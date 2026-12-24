"""Multi-body hydrodynamic interference verification module.

This package provides verification tools for multi-body hydrodynamic
interference, including:
- Analytical wave interference from moving sources/doublets
- Dual-body Wigley hull interference resistance
- Tug-towed ship interference resistance

Usage
-----
>>> from tensorphysics.bem_interference import (
...     run_interference_verification,
...     run_interference_scan,
...     run_spacing_decay,
... )
>>> result = run_interference_verification(Fn=0.25, sL=0.5)
>>> print(result['all_passed'])
True
"""

from .analytical_interference import (
    MovingSource,
    MovingDoublet,
    WaveInterferenceField,
    interference_resistance,
    interference_wave_height,
    analytical_interference_check,
)
from .dual_body import (
    dual_body_geometry,
    dual_body_wave_resistance,
    dual_body_interference_factor,
    dual_body_interference_scan,
    dual_body_spacing_scan,
    dual_body_verification,
)
from .tug_towed import (
    TugTowedConfiguration,
    tug_towed_interference,
    tug_towed_interference_scan,
    tug_towed_verification,
)
from .interference_verification import (
    MultiBodyInterference,
    run_interference_verification,
    run_interference_scan,
    run_spacing_decay,
    run_tug_towed_verification,
)
from ..bem_freq.wigley import (
    michell_integral,
    wigley_iii_wave_resistance,
)

__all__ = [
    # Analytical interference
    'MovingSource',
    'MovingDoublet',
    'WaveInterferenceField',
    'interference_resistance',
    'interference_wave_height',
    'analytical_interference_check',
    # Dual body
    'dual_body_geometry',
    'dual_body_wave_resistance',
    'dual_body_interference_factor',
    'dual_body_interference_scan',
    'dual_body_spacing_scan',
    'dual_body_verification',
    # Tug-towed
    'TugTowedConfiguration',
    'tug_towed_interference',
    'tug_towed_interference_scan',
    'tug_towed_verification',
    # Main interface
    'MultiBodyInterference',
    'run_interference_verification',
    'run_interference_scan',
    'run_spacing_decay',
    'run_tug_towed_verification',
    # Utilities
    'michell_integral',
    'wigley_iii_wave_resistance',
]
