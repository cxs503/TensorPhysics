"""Generate results.json for m34323 FEM→DEM handoff verification."""
import json
import os
import sys

sys.path.insert(0, "src")
from tensorphysics.failure_handoff.beam_cases import SIX_CASES, run_case

os.makedirs("artifacts/m34323", exist_ok=True)

def get_gate(gates, name):
    for g in gates:
        if g.name == name:
            return g
    return None

results = []
for spec in SIX_CASES:
    res = run_case(spec)
    mass_gate = get_gate(res.gates, "mass")
    mom_gate = get_gate(res.gates, "momentum")
    energy_gate = get_gate(res.gates, "energy")
    size_gate = get_gate(res.gates, "fragment_size_consistency")
    
    results.append({
        "length_m": spec.length_m,
        "rate_kind": spec.rate_kind,
        "mass_residual": mass_gate.relative_error if mass_gate else None,
        "momentum_residual": mom_gate.relative_error if mom_gate else None,
        "energy_residual": energy_gate.relative_error if energy_gate else None,
        "size_ks_p_value": size_gate.detail.get("ks_p_value") if size_gate else None,
        "fragment_count": res.cloud.count,
        "total_mass_kg": res.cloud.mass_total_kg,
        "release_kinetic_j": res.release.kinetic_energy_j,
        "gates_passed": res.passed,
    })

with open("artifacts/m34323/results.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
