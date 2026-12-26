"""CPU FP64 acceptance against TensorPhysics and TensorFVM Poisson operators.

Install this checkout with .[torch,physics]. Supply a trusted checkout of
cxs503/TensorFVM at ca7a91d8ae96634f5a2651de8b31d954044c28ee. Only its
standalone projection.py module is needed. Run from the TensorPhysics root
with python examples/infra04_active_pcg.py ../TensorFVM
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch

from tensorphysics.linear_solve import solve_active_spd
from tensorphysics.multigrid import poisson_nd


def load_projection(root):
    path = root / "src/tensorfvm/immersed/projection.py"
    expected = "abc8ba7eb4db9e7f3a07783b524a8f53e875fb8569484c86bedc86289c317b72"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("TensorFVM projection.py differs from the pinned source")
    spec = importlib.util.spec_from_file_location("_tensorfvm_projection", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check(operator, exact, active, *, fixed=None, diagonal=None):
    b = operator(exact)
    result = solve_active_spd(operator, b, active, fixed=fixed,
                              diagonal=diagonal, rtol=1e-11)
    lift = torch.zeros_like(b) if fixed is None else fixed.masked_fill(active, 0.)
    norm = float((b - operator(result.x))[active].norm())
    scale = float((b - operator(lift))[active].norm())
    if not result.converged or result.residual_norm != norm or not norm <= 1e-11 * scale:
        raise AssertionError("active residual or convergence report failed")
    torch.testing.assert_close(result.x, exact, rtol=1e-8, atol=1e-9)
    torch.testing.assert_close(result.x[~active], lift[~active], rtol=0, atol=0)
    metrics = dict(iterations=result.iterations, relative_residual=norm / scale,
                   max_error=float((result.x - exact).abs().max()))
    return result.x, b, metrics


def main(root):
    projection = load_projection(root)
    y, x = torch.meshgrid(torch.arange(24, dtype=torch.float64),
                          torch.arange(36, dtype=torch.float64), indexing="ij")
    active = (y - 12).square() + (x - 11).square() > 16
    field = (x * 0.13).sin() + (y * 0.27).cos()
    _, _, grid = check(poisson_nd, field, active, fixed=field)

    level = projection.build_level(active, outlet_dirichlet=True)
    exact = field.masked_fill(~active, 0.)
    shared, b, fvm = check(level.apply, exact, active, diagonal=level.diag)
    for direct, name in ((True, "superlu"), (False, "native_pcg")):
        solver = projection.MaskedPoisson(active, direct=direct)
        reference = solver.solve(b, tol=1e-11, maxiter=1000)
        relative = float((b - level.apply(reference))[active].norm() / b[active].norm())
        if not relative <= 1e-11:
            raise AssertionError(f"{name} reference failed its residual check")
        torch.testing.assert_close(shared, reference, rtol=1e-8, atol=1e-9)
        fvm[name] = dict(relative_residual=relative,
                         max_difference=float((shared - reference).abs().max()))
    print(json.dumps(dict(active=int(active.sum()), tensorphysics=grid, tensorfvm=fvm),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tensorfvm", type=Path)
    main(parser.parse_args().tensorfvm)
