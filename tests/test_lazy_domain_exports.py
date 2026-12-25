import subprocess
import sys

import pytest


def test_base_import_does_not_load_optional_domains():
    subprocess.run([sys.executable, "-c", """
import sys
import tensorphysics
for name in ("ice_sheet", "multifield_coupling", "fuel_cell"):
    assert "tensorphysics." + name not in sys.modules, name
assert "WinklerPlateParams" in dir(tensorphysics)
"""], check=True)


@pytest.mark.parametrize("module,name", [
    ("ice_sheet", "WinklerPlateParams"),
    ("multifield_coupling", "CouplingDomain"),
    ("fuel_cell", "PEMFCParameters"),
])
def test_lazy_export_identity(module, name):
    import importlib
    import tensorphysics

    domain = importlib.import_module("tensorphysics." + module)
    assert getattr(tensorphysics, name) is getattr(domain, name)
