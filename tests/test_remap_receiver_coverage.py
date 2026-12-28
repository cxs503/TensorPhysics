"""Real mesh overlap coverage must use full receiver volume."""
import numpy as np
import pytest

from tensorphysics.conservative_field_mapping.mesh import HexMesh
from tensorphysics.conservative_field_mapping.overlap import build_overlap_table
from tensorphysics.conservative_field_mapping.remap import (
    RemapResult3D, conservation_report, remap_cell_average, remap_p1_nodal,
)


@pytest.mark.parametrize("shift,expected", [(0., .5), (.25, .375), (1., 0.)])
def test_receiver_volume_coverage(shift, expected):
    source = HexMesh.uniform_grid((1, 1, 1))
    target = HexMesh.uniform_grid((4, 1, 1), (shift, 0, 0, shift + 2, 1, 1))
    table = build_overlap_table(source, target)
    field = np.array([2.])
    result = remap_cell_average(table, field)
    assert result.target_volume == pytest.approx(2.)
    assert conservation_report(result)["covered_fraction"] == pytest.approx(expected)
    assert result.target_integral == pytest.approx(4 * expected)
    for mode in ("average", "p1_recon", "bounded"):
        mapped = remap_p1_nodal(table, field, mode=mode)
        assert conservation_report(mapped)["covered_fraction"] == pytest.approx(expected)


def test_full_receiver_coverage():
    source = HexMesh.uniform_grid((2, 2, 2))
    target = HexMesh.uniform_grid((3, 2, 1))
    table = build_overlap_table(source, target)
    result = remap_cell_average(table, np.ones(source.n_elements))
    assert conservation_report(result)["covered_fraction"] == pytest.approx(1.)


def test_legacy_result_does_not_invent_full_coverage():
    result = RemapResult3D("average", np.ones(1), np.ones(1), 1., 1.)
    assert conservation_report(result)["covered_fraction"] is None
