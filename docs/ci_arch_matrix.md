# Two-architecture CI matrix with kernel-path assertions (W1-AG-10)

Agenda item: `docs/research/hpc_agenda_2026-12.json` → **AG-10** (Agent
developability: per-architecture CI, cross-repository pins and a benchmark
case index).  TensorBench anchor case: `TP-CI-ARCH-MATRIX`
(`benchmarks/cases/tp_ci_arch_matrix/` in the TensorBench repository).

## Hypothesis under test

> If the three core repositories run their core test suites on a single
> commit under at least two instruction-set architectures and assert that a
> vectorised or hand-written kernel path is actually taken on the target ISA
> (not a silent scalar fallback), then a compile-time regression on the
> non-x86 path is caught by CI rather than by a timing anomaly.

Falsified if CI stays single-architecture, or if the kernel-path assertion
can be satisfied by the fallback path.

## What this repository delivers

This repository (TensorPhysics) is the first of the three core repositories
to land the CI-matrix implementation.  It delivers:

| Artifact | Path | Purpose |
|---|---|---|
| Two-architecture workflow | `.github/workflows/tests.yml` | x86-64 leg keeps the python-version matrix (3.10/3.11/3.12); arm64 leg runs one python version on a hosted arm64 Linux runner.  Every leg runs the same commit, generates a `ci_evidence.json` record and uploads it as an artifact. |
| Kernel-path probe | `src/tensorphysics/kernel_path.py` | Reports, for each probed kernel, which implementation path is actually taken at run time, and which path is *expected* on a given ISA family. |
| CI evidence generator | `scripts/ci_evidence.py` | Emits one `ci_evidence.json` record per CI leg, conforming to the TensorBench evidence contract. |
| Probe tests | `tests/test_kernel_path.py` | Positive control (fast path reported, assertion passes) and negative control (forced fallback must fail the assertion). |
| Generator tests | `tests/test_ci_evidence.py` | Contract-field, label-vocabulary, anti-fabrication and malformed-input checks. |

The TensorLBM and TensorFEM legs are out of scope for this mission; the
evidence contract is written so those repositories can add their own legs
without changing anything here.

## The two-architecture matrix

`.github/workflows/tests.yml` `jobs.test`:

| arch | runner | python-version | leg |
|---|---|---|---|
| `x86-64` | `ubuntu-latest` | `3.10` | run |
| `x86-64` | `ubuntu-latest` | `3.11` | run |
| `x86-64` | `ubuntu-latest` | `3.12` | run |
| `arm64` | `ubuntu-24.04-arm` | `3.11` | run |

`arch` is written as the instruction-set family only (`x86-64` / `arm64`);
no site, vendor, node or device-model identifiers appear in the workflow or
in the evidence records.  `fail-fast: false` so a regression on one leg does
not hide the other legs' results.

Each leg:

1. checks out the commit, installs the package and the frozen
   cross-clock solver candidates;
2. runs the core test suite (`python -m pytest`) and records
   `tests_green` into the step output (true only when the suite actually
   ran and passed);
3. **always** (even on a red leg) runs `scripts/ci_evidence.py` to emit
   `ci_evidence.json` with the real `$GITHUB_SHA`, the detected ISA family,
   the probe result and the expected paths;
4. uploads `ci_evidence.json` as an artifact
   (`ci-evidence-<arch>-py<python-version>`).

A later mission merges the per-leg artifacts into the TensorBench evidence
file (one record per (repository, architecture) pair) and runs the
TensorBench workload against it.

## Kernel-path probe

`src/tensorphysics/kernel_path.py` probes two kernels, each with an explicit
fast/fallback branch in the source:

| kernel | fast path | fallback path | branch |
|---|---|---|---|
| `generalized_eigenvalue` | `scipy_eigh` | `numpy_eigh_fallback` | module-level `HAS_SCIPY` flag in `tensorphysics.structural_dynamics.nonlinear_shaft_torsion` |
| `inverse_gaussian_cdf` | `scipy_invgauss` | `normal_approx_fallback` | `from scipy.stats import invgauss` at call time in `tensorphysics.window_engine.mc` |

Design contract:

* `expected_path(arch)` always names the accelerated path for every probed
  kernel on every ISA family (the fast libraries ship wheels for both matrix
  legs and for third-ISA build machines), so a scalar/fallback path can
  **never** satisfy the expectation.
* Fallback path labels deliberately contain a token from
  `FALLBACK_PATH_TOKENS` (`scalar`, `fallback`, `generic`, `portable`,
  `unvectorised`, `unvectorized`) — the same token list the TensorBench
  workload uses — so even a hand-edited record that "expects" the fallback
  is rejected by the contract validator.
* Fault injection: `TP_KERNEL_PATH_FORCE_FALLBACK=1` (or
  `force_fallback=True`) makes the probe report the fallback path for every
  kernel.  The assertion must fail under that condition — that is the whole
  point of the probe (negative control in `tests/test_kernel_path.py`).

CLI usage:

```console
$ python -m tensorphysics.kernel_path
{"arch": "x86-64", "kernel_path_probe": {...}, "kernel_path_expected": {...}, "assertion": "pass"}
```

## Evidence contract

`ci_evidence.json` (schema version `1.0.0`) holds a top-level `records`
array; each record is one (repository, instruction-set architecture) CI leg:

| field | type | meaning |
|---|---|---|
| `repo` | string | repository name (as listed in the TensorBench workload `required_repositories`) |
| `commit` | string | hexadecimal revision of that repository, identical for every architecture leg of the same repository |
| `arch` | string | instruction-set family (`x86-64`, `arm64`, or a third-ISA family name) |
| `tests_green` | boolean | true only when the core test suite actually ran and passed |
| `label` | string | `run` (tests executed) or `compile-only` (build/emulation leg) |
| `kernel_path_probe` | object | kernel name → path actually taken at run time |
| `kernel_path_expected` | object | kernel name → path that must be taken on that architecture |
| `workflow` | string | CI workflow file that produced the leg |

Anti-fabrication rules enforced by `scripts/ci_evidence.py`:

* the commit must be a 7–64 character hexadecimal revision;
* the label must be one of `run` / `compile-only`;
* an explicitly requested `--arch` must be the ISA the machine actually is
  (a leg may never be labelled with an ISA it did not run on);
* `tests_green` defaults to `false` — an unconfirmed leg is not green.

## Local verification (this mission)

* `python3 -m pytest -q tests/test_kernel_path.py tests/test_ci_evidence.py`
  → **19 passed** (probe positive/negative controls, generator contract and
  anti-fabrication checks).
* A local `run` record was generated on this machine
  (`scripts/ci_evidence.py --repo TensorPhysics --commit <HEAD> --tests-green
  true --label run --workflow tests.yml`) and validated by the TensorBench
  `workload.py` (read-only checkout of TensorBench `main`) with
  `--evidence` pointing at it: the record is structurally valid, the
  kernel-path probe passes (`kernel_path_asserted = 1`), and the remaining
  agenda metrics (`architectures_green`, `repositories_green`,
  `case_index_complete`) are 0 because only one repository × one
  architecture leg exists so far — the real multi-architecture evidence
  must come from the CI artifacts after this workflow lands.
* The arm64 leg has **not** been executed locally (no remote/emulated
  compute in this mission); it is declared in the workflow and will be
  exercised by the hosted arm64 runner after merge.
