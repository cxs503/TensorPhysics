"""Set-theory checks plus rejection tests. No generated hardware observations."""

import itertools
import sqlite3

import pytest
from trace_report import inspect_trace, union_length


def test_interval_union_matches_discrete_sets():
    intervals = list(itertools.combinations_with_replacement(range(-2, 4), 2))
    for a, b, c in itertools.product(intervals, repeat=3):
        left = set(range(*a)) | set(range(*b))
        right = set(range(*c))
        both = union_length([a, b, c])
        assert both == len(left | right)
        assert union_length([b, a]) + union_length([c]) - both == len(left & right)
    assert union_length([]) == 0
    with pytest.raises(ValueError):
        union_length([(2, 1)])


def test_missing_export_is_unverified(tmp_path):
    path = tmp_path / "missing.sqlite"
    result = inspect_trace(path)
    assert result["status"] == "unverified" and "overlap_ns" not in result
    assert not path.exists()
    sqlite3.connect(path).close()
    result = inspect_trace(path)
    assert result["status"] == "unverified" and "NVTX_EVENTS" in result["reason"]
    assert "overlap_fraction_shorter" not in result


def test_solver_specific_schema_and_reserved_ranges(tmp_path):
    path = tmp_path / "missing.sqlite"
    default = inspect_trace(path)
    assert default == inspect_trace(path, "FP64_FEM")
    assert default["schema"] == "tensorphysics.a100.stream-overlap/1"
    tgv = inspect_trace(path, "FP64_TGV")
    assert tgv["schema"] == "tensorphysics.a100.tgv-stream-overlap/1"
    assert tgv["status"] == "unverified"
    assert "overlap_ns" not in tgv and "tgv_kernels" not in tgv
    for invalid in ("BF16_TRAIN", "A100_MEASURE", "FP64_UNKNOWN"):
        with pytest.raises(ValueError, match="unknown solver range"):
            inspect_trace(path, invalid)
    assert not path.exists()
