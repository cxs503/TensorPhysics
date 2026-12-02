#!/usr/bin/env python3
"""TP-MASS-CONSERVE-COUPLE: two-reservoir coupling total-mass conservation.

Verifies that the coupled two-reservoir field-exchange layer (TensorPhysics
orchestration: ``Simulation`` + ``CouplingManager`` + ``FieldStore``) conserves
total mass exactly over a multi-step run.

Reference
---------
``relative_total_mass_drift = 0.0`` (dimensionless) -- the exact invariant of the
coupled two-reservoir system (mass conservation law).  The donor reservoir
decrements its own mass by exactly the amount it publishes to the shared field;
the acceptor reservoir increments its mass by exactly the amount it reads from
that field.  Total mass is therefore conserved to floating-point round-off.

Gate
----
``|relative_total_mass_drift| <= 1e-9`` (the spec's ``rel_tol``).  Because the
reference value is the exact zero, the standard relative-error formula
``|got-ref|/|ref|`` is degenerate (division by zero); the meaningful comparison
is the absolute drift of the already-normalised quantity, i.e. ``|got|``.

Usage
-----
    python benchmarks/TP-MASS-CONSERVE-COUPLE/run.py --steps 1000 --dt 0.01
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Make the worktree's src/ importable regardless of the calling cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorphysics import (
    CouplingManager,
    CouplingPhase,
    FieldDescriptor,
    FieldStore,
    Simulation,
    SimulationConfig,
)

#: gate tolerance on the (already-normalised) relative total-mass drift
GATE_REL_TOL = 1e-9


class SourceReservoir:
    """Donor reservoir: transfers mass to the receiver through the field layer.

    Each ``advance`` computes the pending flux (capped by the remaining mass) and
    decrements its own mass by exactly that amount.  The coupling layer then
    publishes the same amount to the shared field, so the receiver's increment is
    bit-for-bit the donor's decrement -- total mass is an exact invariant.
    """

    name = "source"

    def __init__(self, mass0: float = 100.0, rate: float = 1.0) -> None:
        self.mass = float(mass0)
        self.rate = float(rate)
        self.pending_flux = 0.0
        self.transferred = 0.0

    def initialize(self, context) -> None:
        pass

    def advance(self, context) -> None:
        flux = min(self.rate * context.dt, self.mass)
        self.pending_flux = flux
        self.mass -= flux
        self.transferred += flux

    def finalize(self, context) -> None:
        pass

    def snapshot(self, context) -> dict:
        return {"mass": self.mass, "transferred": self.transferred}


class ReceiverReservoir:
    """Acceptor reservoir: accumulates the mass read from the field layer."""

    name = "receiver"

    def __init__(self, fields: FieldStore, mass0: float = 0.0) -> None:
        self.fields = fields
        self.mass = float(mass0)
        self.received = 0.0
        self.received_steps: list[int] = []

    def initialize(self, context) -> None:
        pass

    def advance(self, context) -> None:
        flux = self.fields.read(
            "transfer.mass", current_step=context.step, max_age_steps=0
        )
        self.mass += flux.data
        self.received += float(flux.data)
        self.received_steps.append(flux.step)

    def finalize(self, context) -> None:
        pass

    def snapshot(self, context) -> dict:
        return {"mass": self.mass, "received": self.received}


def build_simulation(
    dt: float,
    end_time: float,
    mass0: float = 100.0,
    rate: float = 1.0,
    record: list | None = None,
):
    """Assemble the two-reservoir coupled simulation on the orchestration layer."""
    fields = FieldStore()
    fields.register(
        FieldDescriptor(
            name="transfer.mass",
            producer="source",
            units="kg",
            location="lumped_reservoir",
        )
    )
    coupling = CouplingManager(fields)
    source = SourceReservoir(mass0=mass0, rate=rate)
    receiver = ReceiverReservoir(fields)

    def publish_flux(context) -> None:
        # The source has advanced; its pending transfer is now available.
        fields.publish(
            "transfer.mass",
            source.pending_flux,
            producer="source",
            step=context.solver.step,
            time=context.solver.time,
        )

    coupling.register(CouplingPhase.AFTER_SOLVER, publish_flux, solver_name="source")

    if record is not None:

        def record_total(context) -> None:
            record.append((context.solver.time, source.mass + receiver.mass))

        coupling.register(CouplingPhase.POST_STEP, record_total)

    simulation = Simulation(
        SimulationConfig(dt=dt, end_time=end_time),
        [source, receiver],
        coupling=coupling,
    )
    return simulation, source, receiver, fields


def run_benchmark(
    steps: int = 1000, dt: float = 0.01, mass0: float = 100.0, rate: float = 1.0
) -> dict:
    """Run the coupled two-reservoir system and measure the total-mass drift."""
    end_time = steps * dt
    trajectory: list[tuple[float, float]] = []
    sim, source, receiver, fields = build_simulation(
        dt, end_time, mass0=mass0, rate=rate, record=trajectory
    )
    m_initial = source.mass + receiver.mass
    t0 = time.time()
    try:
        sim.run()
        elapsed = time.time() - t0
        m_final = source.mass + receiver.mass
        drift = abs(m_final - m_initial) / m_initial
        # max drift over the whole trajectory (stronger than the end point alone)
        max_drift = (
            max(abs(m - m_initial) / m_initial for _, m in trajectory)
            if trajectory
            else drift
        )
        # field-exchange integrity: the receiver got exactly what the source sent
        exchange_balance = abs(receiver.received - source.transferred)
        n_published = fields.read("transfer.mass").version
        return {
            "steps": sim.step,
            "time_end": sim.time,
            "state": sim.state.value,
            "m_initial": m_initial,
            "m_final": m_final,
            "source_mass": source.mass,
            "receiver_mass": receiver.mass,
            "source_transferred": source.transferred,
            "receiver_received": receiver.received,
            "relative_total_mass_drift": drift,
            "max_relative_drift": max_drift,
            "exchange_balance_abs": exchange_balance,
            "field_version": n_published,
            "elapsed_s": elapsed,
            "n_trajectory": len(trajectory),
        }
    finally:
        sim.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--mass0", type=float, default=100.0)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="write the measured result JSON to this path",
    )
    args = ap.parse_args()

    result = run_benchmark(
        steps=args.steps, dt=args.dt, mass0=args.mass0, rate=args.rate
    )
    print(json.dumps(result, indent=2))

    drift = result["relative_total_mass_drift"]
    ok = drift <= GATE_REL_TOL
    print(
        f"\nGATE: relative_total_mass_drift = {drift:.3e} "
        f"(tolerance {GATE_REL_TOL:.0e}) -> {'PASS' if ok else 'FAIL'}"
    )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
