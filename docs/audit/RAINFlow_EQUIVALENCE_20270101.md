# TAC-03 rainflow equivalence: bounded diagnostic, not a qualification

Actual CPU run using NumPy and the exact source objects below:
- TensorPhysics commit 28a8fda5f93079197239613e4373426280077d34, src/tensorphysics/fatigue/rainflow.py (1af9e06d115f06500ea6c7040ea33013dc1998cb; legacy and stack functions).
- Same TensorPhysics commit, src/tensorphysics/ice_fatigue_life_chain/rainflow.py (2382c48540938946f1fce0e4d2b3e2cda94fd301).
- TensorDEM commit 182c0d5c51e3821c6b15e6bcf7a28d45f9f1a20b, src/tensordem/whipping/rainflow.py (12352dfd0ca5def70acc4ff497eeca8b7e218f3e).

Run in an environment with NumPy, using the pinned checkouts or exact verified source files:

```sh
python tools/audit/audit_rainflow_equivalence.py \
  --physics PATH_TO_PHYSICS_RAINFLOW --physics-oid 1af9e06d115f06500ea6c7040ea33013dc1998cb \
  --ice PATH_TO_ICE_CHAIN_RAINFLOW --ice-oid 2382c48540938946f1fce0e4d2b3e2cda94fd301 \
  --dem PATH_TO_DEM_RAINFLOW --dem-oid 12352dfd0ca5def70acc4ff497eeca8b7e218f3e \
  --json evidence.json
```

Exit 1 is the observed DIVERGENCE, not a passing qualification. Exit 2 with a mismatched source hash was independently exercised locally. Exact source object bytes were verified before execution. Range, mean and full/half cycle weights are grouped explicitly; sum(count * range^3) is a diagnostic proxy, not physical fatigue life or a design-approved S-N curve. Six of seven histories diverge; the asymmetric open history has no analytic acceptance claim. The nested closed example follows the existing TensorPhysics tests/test_spectral_fatigue.py control (inner range 1, outer 20). Other simple expected cases use explicit half-cycle and closed-excursion conventions; this is not an independently certified implementation of ASTM E1049. The historical legacy-versus-stack divergence is already documented in that test; this audit extends the comparison to DEM and the ice-chain method. Do not replace any public function/legacy evidence until owners review boundary conventions, run independent reference tests and quantify effect on real fatigue workflows. No solver changes, no new scientific pass, no tolerance changes. Producer ChatGPT/OpenAI, accountable maintainer cxs503.
