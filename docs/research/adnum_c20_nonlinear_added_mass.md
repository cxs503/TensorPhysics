# ADNUM C20 — nonlinear added-mass coupling with a common physical residual

Parent [TensorPlatform #1405](https://github.com/cxs503/TensorPlatform/issues/1405). Base TensorPhysics main fa55ca570e68d3306afb76f1c8d0df453b8a9c27. Classical numerical methods only.

## Model and matched algorithms

This reduced verification system extends the existing chain_ledger added-mass interface benchmark from linear to nonlinear structural restoring force. It is a coupling-algorithm reference, not a spatially resolved CFD/FEM solver. No specialist solver kernels are replaced.

Let q,v be structural displacement/velocity, a the midpoint acceleration, f the fluid reaction. M_s is positive diagonal, A is symmetric positive semidefinite constant added mass, k>0 and c>=0 are componentwise linear and cubic stiffness. No damping or forcing. Use implicit midpoint:
q_mid=q+dt*v/2+dt^2*a/4;
R_s=M_s*a+k*q_mid+c*q_mid^3-f;
R_f=f+A*a.
The same force-balance residual [R_s;R_f] is solved by all six methods.

Monolithic analytic Jacobian has blocks [D,-I;A,I], D=M_s+dt^2/4*diag(k+3*c*q_mid^2). FD forms the same full block Jacobian via central coordinate perturbations (h=1e-5*max(1,abs(z_i))). AD uses torch.func.jacrev on the shared residual. All three use the same dense linear solve, backtracking and termination; default analytic. No AD through previous time steps or model training.

Partitioned methods reuse the existing solve_interface accelerator (none, vector Aitken, IQN-ILS). The adapter computes f=-A*a at the old interface iterate, then solves the monotone dry nonlinear structural equation componentwise by Newton with its own local numerical gate. This is not an alternative physical equation. No double counting of added mass. The new optional convergence_test callback in solve_interface selects the physical-force norm for this campaign without changing the legacy default stopping rule; fixed-point norm and accelerator remainder handling are still recorded. All six paths are accepted only when the common L2 force residual <=1e-10, with max 80 outer iterations per step. Unrelaxed divergence detection and existing IQN/Aitken updates are retained. Failure does not mutate inputs.

Energy E=0.5*v^T(M_s+A)v+sum(0.5*k*q^2+0.25*c*q^4). For midpoint integration of the cubic restoring force, the exact discrete identity is Delta E=sum(c*q_mid*(Delta q)^3/4) at a converged step. Audit this identity rather than demand exact conservation of the quartic potential by ordinary midpoint.

## Reproduction and provenance

```sh
python -m pip install -e '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_nonlinear_added_mass.py
python -m examples.adnum_c20 --output c20_evidence.json
python -m examples.adnum_c20_memory
base64 -d docs/research/adnum_c20_cpu_summary.json.gz.b64 | gzip -d > c20_remote_summary.json
```

Local isolated source replay (GitHub DNS unavailable in execution container), not a full checkout. Intel Xeon Platinum 8573C, x86_64, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, FP64 one thread. Existing solve_interface source fingerprint before patch length 3300/FNV1a32 94ae33f3; after patch length 3712/FNV1a32 3a03c684; both match the connector-retrieved function. The full legacy module is preserved remotely, while replay used the function and CouplingResult excerpt. Four new solver/test/benchmark/probe Git blob hashes match executed local files. Final 12 targeted tests passed (3.09 s); initial 11 passed. Legacy default and optional convergence predicate regression are explicitly tested; full repository CI remains unverified.

Decoded compact summary SHA256 d6f24ad8f147c115faf08a3751500ffcdef512a4bd045cd7aa6bfad93b1573cb. It records every final timing sample (rounded to ns), status, maximum metrics, representative failure endpoints, independent reference checks, memory, and initial failed configurations. Full exact initial/final raw histories and samples retained in local reproduction archive:
- final c20_evidence.json SHA256 4799565d99fba8bf9138640ec99ee62eb31c5850cd48164b0d2acbb733db4309
- initial_small.json f7003312c5a6b54a65a68ae43d2280c55a07647fe3029521c29da2283828e37b
- initial_large.json 61e07d253837b0d4e014f9a4e32af514889c3b708bffd3f543151534bd912241
- c20_memory.json 7204f6c2b537bb6c5fa80977172102f10708ca3e9fe297e00cea1ea984d8c641

## Experiment and acceptance

n=4/16/64 structural DOFs; monolithic unknown dimension 2n. Synthetic positive masses, tridiagonal SPD added-mass matrix scaled so beta=lambda_max(M_s^-1/2 A M_s^-1/2)=0.2/2/12; nonuniform stiffness and initial displacements/velocities. Eight midpoint steps, t_end=.2, dt=.025. Separate NumPy/SciPy DOP853 solve of the reduced wet-mass ODE (rtol=1e-12, atol=1e-14), with Cholesky elimination, provides a high-accuracy temporal reference. Three linear-case comparisons to independent generalized eigenmode closed-form solution show DOP853 reference relative discrepancy <=2.065e-14. These are reduced-model verification, not empirical or continuum FSI validation.

Predefined acceptance: common force residual <=1e-10, final relative state error <.005, total energy drift <.005, discrete energy identity defect <1e-10. 270 final formal trajectories (3 sizes x 3 ratios x 6 methods x 5 repetitions; warmup excluded); 240 PASS, 30 FAIL. All 30 final failures belong to unrelaxed partitioned iteration at beta 2 or 12; divergence detected at first time step after 14 or 4 updates respectively. Aitken, IQN-ILS, all monolithic backends and weak unrelaxed cases pass at all measured sizes.

First experiment used stricter fixed-point convergence <=1e-12 internally in the partitioned route, plus the same physical residual check. It had 225 PASS/45 FAIL; 15 additional IQN-ILS failures at n=64 were iteration caps at fixed-point residual 3.19e-12 to 6.66e-12, not divergent. These are not proof of intrinsic IQN failure. The final rerun uses the common physical stopping test for every method, avoiding a biased comparison. The physical gate itself was not relaxed. Initial and final timing datasets are not pooled.

All passing final runs: max state relative error 6.09705e-4, max energy drift 2.19910e-5, max discrete energy defect 1.31603e-12, max common force residual 9.27379e-11. Maximum relative discrepancy of representative passing trajectories from matched analytic trajectory 1.76234e-11.

## Measured CPU costs (median ms, five runs)

| n | beta | Unrelaxed | Aitken | IQN-ILS | Analytic mono | FD mono | AD mono |
|---:|---:|---:|---:|---:|---:|---:|---:|
|4|.2|14.965|10.391|10.820|4.134|4.900|17.116|
|4|2|FAIL|14.890|10.662|3.712|4.153|16.354|
|4|12|FAIL|18.511|12.223|4.215|5.035|15.825|
|16|.2|17.173|10.771|17.744|4.345|4.925|17.540|
|16|2|FAIL|16.839|47.645|5.023|6.145|19.892|
|16|12|FAIL|27.001|45.694|4.645|5.993|20.392|
|64|.2|20.907|13.394|24.345|6.742|10.646|22.803|
|64|2|FAIL|21.707|37.302|6.682|9.244|22.290|
|64|12|FAIL|29.395|61.339|7.598|9.724|20.682|

All monolithic trajectories use 16 Newton corrections. At n64 beta12, Aitken uses 168 outer updates, IQN-ILS 208; AD mono 1.42x faster than Aitken and 2.97x faster than IQN-ILS but 2.72x slower than analytic mono. Different iteration costs prevent an iteration-count-only conclusion. The speed gain over partitioning is due to monolithic coupling and this reduced model; automatic differentiation itself introduces overhead relative to the same analytic Newton algorithm. Timing includes trajectory diagnostics, not independent reference construction. Failures have measured times in the evidence but are not qualified speed comparators. Partitioned adapter uses NumPy, monolithic paths Torch, so cross-strategy timings include implementation/runtime differences.

Local derivative construction: 63 timed calls, n=4/16/64, 7 repeats/method. Each of four blocks checked independently. Maximum FD relative difference 1.30115e-11; AD vs analytic measured zero across these configurations.

| n | Analytic ms | FD ms | AD ms |
|---:|---:|---:|---:|
|4|.026361|.073604|.533057|
|16|.030516|.080776|.611802|
|64|.035771|.257865|1.063223|

No claim that this full dense Jacobian is within the scalar reverse-mode 3x criterion.

## Temporal order and memory

Fixed n16 beta2, analytic midpoint errors at 4/8/16 steps: 5.099153e-4, 1.277570e-4, 3.195669e-5. Orders 1.99686 and 1.99921. Independent time integrator reference for same ODE; no spatial convergence claim.

Nine independent-process RSS high-water probes (three small warmups, one target Jacobian each). At n512 (1024x1024 full tangent, output 8 MiB), analytic/FD/AD incremental RSS 14.520/51.785/26.461 MiB, total peak 311.934/349.602/381.797 MiB. One probe per configuration; high-water increment is allocator-dependent, not exact working set or complete trajectory memory. AD absolute process peak highest despite lower increment than FD. No GPU measurement.

## Remaining gates

Full checkout CI, independent reproduction, higher-dimensional actual flow and structural discretizations, consistent interface transfer and Jacobian action/preconditioning, larger heterogeneous and nonconstant added-mass models, external FSI validation, GPU/SDAA and fair sparse-vs-dense cost comparisons remain open. This is C20's first reduced nonlinear reference evidence, not full FSI engineering qualification or publication acceptance.
