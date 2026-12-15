"""C2 evidence regression: distinct producer/consumer mass and volume.

Controlled upstream responses test rejection paths only. The final test
executes the real handoff pipeline and checks its non-normalized evidence.
"""
from types import SimpleNamespace
import pytest
import tensorphysics.failure_handoff as upstream
from tensorphysics.ice_fem_dem_coupling.fracture_handoff import run_fracture_handoff


@pytest.fixture
def handoff(monkeypatch):
    result = SimpleNamespace(
        packet={"area_total_m2": 0.2, "fracture_layer_thickness_m": 0.05},
        fragment_set=SimpleNamespace(volume_total_m3=0.01, mass_total_kg=9.17, count=2),
        criteria=lambda: {"C1_area_relative_error": 0.0},
        idempotency={"equal": True},
    )
    called = {}

    def controlled_response(**kwargs):
        called.update(kwargs)
        return result

    monkeypatch.setattr(upstream, "run_handoff", controlled_response)
    return result, called


def test_measured(handoff):
    r = run_fracture_handoff()
    assert r.volume_fem_m3 == pytest.approx(0.01)
    assert r.volume_dem_m3 == pytest.approx(0.01)
    assert r.mass_fem_kg == pytest.approx(9.17)
    assert r.mass_dem_kg == pytest.approx(9.17)
    assert r.c2_pass


def test_density_forwarded(handoff):
    h, called = handoff
    h.fragment_set.mass_total_kg = 10
    assert run_fracture_handoff(density_kg_m3=1000).c2_pass
    assert called["density_kg_m3"] == 1000


def test_wrong_mass(handoff):
    handoff[0].fragment_set.mass_total_kg = 9.17 * 1.03
    r = run_fracture_handoff()
    assert r.mass_error_rel == pytest.approx(0.03)
    assert not r.c2_pass


def test_wrong_volume(handoff):
    handoff[0].fragment_set.volume_total_m3 = 0.012
    r = run_fracture_handoff()
    assert r.volume_error_rel == pytest.approx(0.2)
    assert not r.c2_pass


def test_missing_geometry(handoff):
    del handoff[0].packet["fracture_layer_thickness_m"]
    with pytest.raises(KeyError):
        run_fracture_handoff()


def test_invalid_geometry(handoff):
    handoff[0].packet["area_total_m2"] = float("nan")
    with pytest.raises(ValueError):
        run_fracture_handoff()


def test_invalid_density(handoff):
    with pytest.raises(ValueError):
        run_fracture_handoff(density_kg_m3=-1)
    assert not handoff[1]


def test_bad_seal(handoff):
    handoff[0].idempotency["equal"] = False
    assert not run_fracture_handoff().c2_pass


def test_real_pipeline_mass_and_volume(monkeypatch):
    actual_run = upstream.run_handoff
    evidence = {}

    def observe(**kwargs):
        evidence["run"] = actual_run(**kwargs)
        return evidence["run"]

    monkeypatch.setattr(upstream, "run_handoff", observe)
    r = run_fracture_handoff(dims=(16, 8, 4), duration_s=0.01, density_kg_m3=917.0)
    h = evidence["run"]
    expected_volume = h.packet["area_total_m2"] * h.packet["fracture_layer_thickness_m"]
    assert expected_volume > 0
    assert expected_volume != pytest.approx(1.0)
    assert r.volume_fem_m3 == pytest.approx(expected_volume)
    assert r.volume_dem_m3 == pytest.approx(h.fragment_set.volume_total_m3)
    assert r.mass_fem_kg == pytest.approx(917.0 * expected_volume)
    assert r.mass_dem_kg == pytest.approx(h.fragment_set.mass_total_kg)
    assert h.settings["density_kg_m3"] == 917.0
    assert r.c2_pass
