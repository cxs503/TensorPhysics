#!/usr/bin/env python3
"""Opt-in entry point for the isolated Hard-H7 repair."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_HERE = Path(__file__).resolve()
_SPEC = importlib.util.spec_from_file_location("_hard_step5_solver_entry", _HERE.with_name("solver.py"))
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover
    raise ImportError("cannot load isolated solver")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

if __name__ == "__main__":
    _MODULE.main()
