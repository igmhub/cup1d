# T6 Likelihood, support and joint covariance

Status: complete. The DR1+hires/`forest_mpg_gp` log density is one pure NumPy/JAX function that matches the NumPy `Likelihood`.

## Changes

- `cup1d.numerics.likelihood`: `prepare_likelihood` freezes the ordered bounds, Gaussian priors (none in the baseline), the 802-entry data vector in `joint_keys` order (DESI 681, hires 121), the joint inverse covariance used by `covariance_method: inverse` with `include_logdet: false`, the Cholesky factor of `joint_cov_P1D_kms` for an independent chi2, and the 15 pairwise training hulls (with `hull_margin` 0.05 and the `hull_extend` extension already applied by `TrainingDomain`) as one matrix of half-plane rows checked at every redshift with the hull tolerance. Setup rejects Cholesky/log-det, analytic marginalization, star priors or data sets outside one joint covariance.
- `build_log_density`: support = flat bounds & physical emulator inputs (`admissible_inputs` rules) & hull & finite positive projected P1D & finite chi2, evaluated for every row without filtering. `log_density` is `-inf` outside the support and unfloored inside; `legacy_log_posterior` reproduces `log_prob_and_blobs_batch` (`min_log_like` floor) and `legacy_blob` its NaN placeholders outside bounds. Counters and blinding stay outside.
- T5 forward model: rows with inadmissible inputs are evaluated at fixed safe inputs (those of the stored parameter values) so they stay finite; `inputs_admissible` is returned.

## Acceptance checks

| Check | Result |
| --- | --- |
| `pytest -q tests/test_jax_likelihood.py` | 2 passed in 43.3 s. 36 cube points: the 8 T0 reference points, 10 near the initial fit, 14 in a wide cloud reaching the hull, and 4 at/just outside flat bounds; 10 admitted, 26 rejected (3 by bounds, 24 by the hull; overlapping). NumPy, JIT JAX and scalar evaluations give exactly the NumPy likelihood's support decisions; admitted legacy and strict log posteriors agree within 1e-5 (measured max 8.0e-10 NumPy, 4.9e-10 JAX); rejected points get the floor / `-inf`; blobs agree (rtol 1e-12); the hull decision equals `TrainingDomain.inside` at every in-bounds point; the Cholesky chi2 equals the inverse chi2 (rtol 1e-10); CAMB entry points were patched to raise. The jaxpr has no callback. JIT gradients in cube coordinates at two admitted points are finite and match central differences for all 53 parameters (< 1e-4 of the gradient norm); a batch of 8 mixed admitted/rejected rows has finite gradients and exactly zero gradient for rejected rows. |
| Smoke run at the T0 points | Initial chi2: NumPy evaluator 802.2335942887653, JIT JAX 802.2335942886607, frozen 802.2335942886596. |
| T0 frozen verification | Passed, chi2 `802.2335942886596`. |
| `pytest -q` in cup1d | 18 passed, 2 known warnings, 266 s. |

The first T6 run had 1 failure: blobs of the out-of-bounds point are NaN placeholders in the NumPy batch posterior, while the evaluator returned the computed star parameters. A separate `legacy_blob` now reproduces the NumPy convention; `blob` keeps the physical values. No checks were skipped. Limitation: no point inside the flat bounds had inadmissible physical inputs, so that rejection branch is exercised only through code shared with the safe-input gradient test, not by a NumPy comparison.
