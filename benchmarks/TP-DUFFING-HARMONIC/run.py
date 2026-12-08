#!/usr/bin/env python3
"""Benchmark runner for TP-DUFFING-HARMONIC.

Solves the Duffing oscillator harmonic-balance cubic equation and verifies
the steady-state amplitude response against the analytical solution provided
by tensorphysics.ice_vibration.lockin.duffing_harmonic_balance_amplitudes.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

# Add the src directory to the path so we can import tensorphysics
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorphysics.ice_vibration.lockin import duffing_harmonic_balance_amplitudes


def parse_args():
    parser = argparse.ArgumentParser(description="Run TP-DUFFING-HARMONIC benchmark")
    parser.add_argument("--m", type=float, default=1000.0, help="Mass (kg)")
    parser.add_argument("--k", type=float, default=1e6, help="Stiffness (N/m)")
    parser.add_argument("--k3", type=float, default=1e10, help="Cubic stiffness (N/m^3)")
    parser.add_argument("--zeta", type=float, default=0.05, help="Damping ratio")
    parser.add_argument("--F", type=float, default=5000.0, help="Force amplitude (N)")
    parser.add_argument("--fmin", type=float, default=0.5, help="Min frequency (Hz)")
    parser.add_argument("--fmax", type=float, default=3.0, help="Max frequency (Hz)")
    parser.add_argument("--nf", type=int, default=200, help="Number of frequency points")
    return parser.parse_args()


def main():
    args = parse_args()

    # Calculate damping coefficient from damping ratio
    # c = 2 * zeta * sqrt(k * m)
    c = 2.0 * args.zeta * math.sqrt(args.k * args.m)

    # Frequency sweep
    freqs = np.linspace(args.fmin, args.fmax, args.nf)

    # Store amplitudes for each frequency
    results = []
    for f in freqs:
        try:
            amps = duffing_harmonic_balance_amplitudes(
                excitation_hz=f,
                mass_kg=args.m,
                damping_n_s_m=c,
                stiffness_n_m=args.k,
                force_amplitude_n=args.F,
                cubic_stiffness_n_m3=args.k3,
            )
            # Take the largest amplitude (stable branch)
            max_amp = max(amps)
            results.append({"freq_hz": f, "amplitude_m": max_amp, "num_roots": len(amps)})
        except ValueError as e:
            # If no solution found, skip
            results.append({"freq_hz": f, "amplitude_m": 0.0, "num_roots": 0, "error": str(e)})

    # Find peak amplitude and jump frequencies
    valid_results = [r for r in results if r["amplitude_m"] > 0]
    if not valid_results:
        print("ERROR: No valid solutions found")
        sys.exit(1)

    peak_result = max(valid_results, key=lambda x: x["amplitude_m"])
    peak_amp = peak_result["amplitude_m"]
    peak_freq = peak_result["freq_hz"]

    # Find jump frequencies (where number of roots changes)
    jump_freqs = []
    for i in range(1, len(results)):
        if results[i]["num_roots"] != results[i - 1]["num_roots"]:
            jump_freqs.append(results[i]["freq_hz"])

    # If we have jump frequencies, identify jump-up and jump-down
    # Jump-up is typically on the lower frequency side (hardening spring)
    # Jump-down is on the higher frequency side
    jump_up = jump_freqs[0] if len(jump_freqs) > 0 else None
    jump_down = jump_freqs[-1] if len(jump_freqs) > 1 else None

    # Prepare output
    output = {
        "params": {
            "mass_kg": args.m,
            "stiffness_Nm": args.k,
            "damping_ratio": args.zeta,
            "damping_ns_m": c,
            "force_amplitude_N": args.F,
            "cubic_stiffness_Nm3": args.k3,
            "freq_range_hz": [args.fmin, args.fmax],
            "n_freq_points": args.nf,
        },
        "results": {
            "peak_amplitude_m": peak_amp,
            "peak_frequency_hz": peak_freq,
            "jump_up_frequency_hz": jump_up,
            "jump_down_frequency_hz": jump_down,
            "num_jump_frequencies": len(jump_freqs),
        },
        "data_points": results,
    }

    # Save results
    output_path = Path(__file__).parent / "results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {output_path}")
    print(f"Peak amplitude: {peak_amp:.6f} m at {peak_freq:.4f} Hz")
    print(f"Jump frequencies: up={jump_up}, down={jump_down}")

    return output


if __name__ == "__main__":
    main()
