"""Real filesystem failure probes; no external solver or scientific result is fabricated.

Run these permission regressions as an unprivileged user (as on hosted CI).
"""
import pytest

from tensorphysics.hull_icebelt_fem import xcheck


def test_inaccessible_main_root_is_unknown(tmp_path, monkeypatch):
    locked = tmp_path / 'locked'
    locked.mkdir()
    monkeypatch.setattr(xcheck, 'B1_MAIN_ROOT', locked)
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            (locked / 'backend').stat()
        result = xcheck.probe_b1_chain(roots=[str(locked)])
        assert result['status'] == 'NOT_AVAILABLE'
        assert result['merged_to_main'] is None
        assert 'WITHHELD' in result['evidence_grade']
        assert any(e['error'] == 'PermissionError' for e in result['probe_errors'])
        assert '_module' not in result
    finally:
        locked.chmod(0o700)


def test_absent_main_root_is_distinct(tmp_path, monkeypatch):
    absent = tmp_path / 'absent'
    monkeypatch.setattr(xcheck, 'B1_MAIN_ROOT', absent)
    result = xcheck.probe_b1_chain(roots=[str(absent)])
    assert result['status'] == 'NOT_AVAILABLE'
    assert result['merged_to_main'] is False
    assert result.get('probe_errors', []) == []
    assert 'WITHHELD' in result['evidence_grade']


def test_unreadable_source_never_imported(tmp_path, monkeypatch):
    root = tmp_path / 'checkout'
    path = root / 'backend' / 'modules' / 'ice_fullscale' / 'ice_physics.py'
    path.parent.mkdir(parents=True)
    path.write_text('# permission probe only; not a solver\n')
    monkeypatch.setattr(xcheck, 'B1_MAIN_ROOT', root)
    path.chmod(0)
    try:
        with pytest.raises(PermissionError):
            path.read_bytes()
        result = xcheck.probe_b1_chain(roots=[str(root)])
        assert result['status'] == 'NOT_AVAILABLE'
        assert result['merged_to_main'] is True
        assert 'WITHHELD' in result['evidence_grade']
        assert any(e['path'] == str(path) and e['error'] == 'PermissionError'
                   for e in result['probe_errors'])
        assert '_module' not in result
    finally:
        path.chmod(0o600)
