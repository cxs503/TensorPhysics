"""The DEM integration gate must not mix its solver checkout with core pins."""
from pathlib import Path
import subprocess

import yaml

ROOT = Path(__file__).resolve().parent
# Allow running this test in an isolated checkout as well as tests/ in CI.
if not (ROOT / '.github').is_dir():
    ROOT = ROOT.parent


def _workflow():
    path = ROOT / '.github/workflows/research-benchmark-dem3d-bending.yml'
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def _steps():
    return _workflow()['jobs']['integration']['steps']


def test_core_gate_uses_isolated_frozen_environment():
    step = next(s for s in _steps() if s.get('name') == 'Run TensorPhysics tests')
    command = step['run']
    assert 'python -m venv "$core_env"' in command
    assert '"$core_env/bin/python" -m pip install' in command
    assert '-r requirements-cross-clock.txt' in command
    assert 'env -u PYTHONPATH PATH="$core_env/bin:$PATH" bash scripts/run_core_ci_matrix.sh' in command
    assert step['if'] == "${{ !cancelled() && steps.install.outcome == 'success' }}"
    subprocess.run(['bash', '-n'], input=command, text=True, check=True)


def test_dem_pin_and_scientific_evidence_before_full_suite():
    steps = _steps()
    dem = next(s['with'] for s in steps if s.get('with', {}).get('repository') == 'cxs503/TensorDEM')
    assert dem['ref'] == '8ca4b0f397d269e0771246c88627e0f832306d2f'
    names = [s.get('name') for s in steps]
    assert names.index('Run bending research loop') < names.index('Check evidence lineage')
    assert names.index('Check evidence lineage') < names.index('Upload evidence')
    assert names.index('Upload evidence') < names.index('Run pinned DEM bending regression') < names.index('Run TensorPhysics tests')
    assert next(s['run'] for s in steps if s.get('name') == 'Run pinned DEM bending regression') == 'python -m pytest -q tests/test_research_benchmark_dem3d_bending.py'


def test_dependency_changes_trigger_both_events():
    events = _workflow()['on']
    required = {'scripts/run_core_ci_matrix.sh', 'requirements-cross-clock.txt',
                'benchmarks/suboff_ct_geom_grad/pinned.json',
                'tests/test_suboff_ct_geom_grad_lbm_regression.py',
                'tests/test_ci_dem3d_bending_isolation.py'}
    for event in ('pull_request', 'push'):
        assert required <= set(events[event]['paths'])
