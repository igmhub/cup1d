# T1 backend and prepared-state contract

Status: complete for the T1 contract. The physical JAX likelihood is deferred to T2–T6.

## Changes

- Added `cup1d.numerics` with a per-evaluator NumPy or JAX namespace. NumPy remains the default. JAX is imported only when selected and requires float64 to have been enabled before setup.
- Added ordered named-parameter adapters, a frozen joint Gaussian prepared-state example, scalar/batch diagnostics and strict cube support. The example uses one concatenated data vector and a full inverse covariance with a nonzero cross-dataset block.
- Added a strict capability gate for the current DR1+hires ForestFlow settings, an optional `jax` dependency extra, and `docs/numerical_backends.rst` describing the interface. This is a contract for later integration; it does not switch the existing likelihood to JAX.

## Acceptance checks

| Check | Result |
| --- | --- |
| `pytest -q tests/test_numerical_contract.py` | 5 passed in 2.42 s: NumPy scalar/batch/bounds, JAX value/JIT/batch/gradient versus central finite differences, missing-JAX simulation for NumPy, named ordering, and baseline capability rejection. |
| `pytest -q` in cup1d | 10 passed, 1 warning in 17.74 s. The existing DR1 result-reload warning says `hull_reject` differs from the frozen result; it uses the frozen configuration. |
| `python scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify` | Passed after T1; DR1+hires initial chi2 remains `802.2335942886596`, joint covariance SHA-256 unchanged, and the frozen stage arrays match. |

No checks failed or were skipped in the final T1 validation. The synthetic Gaussian exercises the numerical interface; it is not evidence that the physical JAX likelihood is complete. LaCE and ForestFlow source code was not changed in T1, and their T0 regressions were already recorded in `T0_REPORT.md`.
