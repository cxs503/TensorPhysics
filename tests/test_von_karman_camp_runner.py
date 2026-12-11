"""Regression test for the TP-VONKARMAN-CAMP benchmark runner (m31487).

The benchmark's shipped ``repro_cmd`` is

    python benchmarks/TP-VONKARMAN-CAMP/run.py --nu 0.3 --w0_h 1.0 --n_elem 40

and it must work as-is, with no external ``PYTHONPATH``.  A previous revision
inserted a non-existent ``benchmarks/src`` onto ``sys.path`` (one ``..`` too
few), so the repro command crashed with ``ModuleNotFoundError: No module named
'tensorphysics'`` and the independent re-verification could not close the loop.

These tests fail on that broken revision and pass once the runner resolves the
repository ``src`` tree correctly.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_PY = os.path.join(REPO_ROOT, "benchmarks", "TP-VONKARMAN-CAMP", "run.py")


def _load_runner_module():
    """Import run.py as a module (executes its module-level path setup)."""
    spec = importlib.util.spec_from_file_location("tp_vonkarmann_camp_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_resolves_repo_src():
    """_find_repo_src must return the worktree's src dir containing tensorphysics."""
    mod = _load_runner_module()
    src = mod._find_repo_src()
    assert os.path.isdir(src), f"resolved src does not exist: {src}"
    assert os.path.isdir(os.path.join(src, "tensorphysics")), (
        f"resolved src has no tensorphysics package: {src}"
    )
    # Must be this worktree's src, not a shadowing installed copy.
    assert os.path.realpath(src) == os.path.realpath(os.path.join(REPO_ROOT, "src"))


def test_repro_command_imports_without_pythonpath():
    """The shipped repro command must import the solver with no PYTHONPATH.

    Runs ``run.py --help`` in a fresh interpreter with ``PYTHONPATH`` removed.
    ``--help`` still triggers the module-level ``tensorphysics`` import, so a
    broken path setup fails here with a non-zero exit code.
    """
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [sys.executable, RUN_PY, "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"run.py --help failed (rc={proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
    assert "usage" in proc.stdout.lower()
