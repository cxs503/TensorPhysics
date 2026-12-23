"""MT Uikku anchor (Part B, criterion C4).

Physics
-------
MT Uikku is a real icebreaker that conducted ice resistance tests in the
Finland-Sweden ice corridor (Hu & Zhou 2016).  The available data is an
ice-resistance time series, not an acceleration-PSD record.

Therefore, the spectral-shape criterion C4 (numerical PSD peak frequency
vs experimental error <= 10 %) is declared **WITHHELD** — no experimental
acceleration PSD is available for direct comparison.

We provide a placeholder function that returns the WITHHELD status and
a reference to the available resistance data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

__all__ = [
    "UikkuAnchor",
    "get_uikku_anchor",
]


@dataclass
class UikkuAnchor:
    """MT Uikku experimental anchor status."""
    available: bool
    data_type: str  # "resistance" or "acceleration_psd"
    reference: str
    c4_status: str  # "WITHHELD" or "PASS"/"FAIL"
    peak_frequency_error: float = None
    spectral_shape_match: bool = None


def get_uikku_anchor() -> UikkuAnchor:
    """Return the MT Uikku anchor status.

    C4 is WITHHELD because only ice-resistance data is available,
    not acceleration-PSD.
    """
    return UikkuAnchor(
        available=True,
        data_type="resistance",
        reference="Hu & Zhou (2016), Ice resistance of MT Uikku in Finland-Sweden ice corridor",
        c4_status="WITHHELD",
        peak_frequency_error=None,
        spectral_shape_match=None,
    )
