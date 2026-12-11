# T9 User API, result compatibility and documentation

Status: complete. A user picks the backend and sampler in YAML without touching any scientific setting. Results record what produced them and reload through the right adapter, and older products still load.

## Changes

- **Configuration:** three new keys in both defaults YAMLs (group "Inference", after `mcmc`):
  - `numerical_backend: numpy | jax`
  - `sampler: emcee | nuts`
  - a `nuts` block: `num_warmup`, `num_samples`, `num_chains`, `seed`, `target_accept_prob`, `max_tree_depth`, `dense_mass`, `chain_method`.
  - Omitted settings give NumPy + emcee. `INFERENCE_DEFAULTS["nuts"]` mirrors the block.
  - Paired examples: `configs/hires/hires_forestflow_jax.yaml` (JAX + emcee) and `hires_forestflow_jax_nuts.yaml` (JAX + NUTS). Both use `base_config: hires_forestflow.yaml` and set `out_folder` explicitly.
  - Extras: `cup1d[jax]` and `cup1d[nuts]` (`jax`, `numpyro`).
- **`Analysis`:** validates the choice (`sampler: nuts` needs `jax`) and calls `Fitter.set_numerical_backend`. `run_sampler` dispatches to emcee or to `Fitter.run_nuts` (rank 0).
- **`Fitter`:**
  - `set_numerical_backend("jax")`: runs `validate_jax_baseline`, then sets up `compiled_residuals`. The least-squares minimizer and the Gauss–Newton errors then use exact Jacobians, the Nelder–Mead check uses the compiled posterior, and emcee evaluates every batch with the compiled posterior (`_jax_log_prob_and_blobs_batch`: same values, `min_log_like` floor and NaN blob placeholders as `log_prob_and_blobs_batch`). A redshift mask stays on NumPy.
  - `run_nuts`:
    - Starts are drawn as the emcee walkers (`get_initial_walkers`, own seed); the Gauss–Newton cube covariance gives the dispersion and the initial mass matrix.
    - The chain is stored in the existing layout with explicit axes: `chain` `(draw, chain, n)`, `lnprob` (ordinary cup1d log posterior), `blobs` (blinded). Warmup is not stored: `nburn = 0`, `thin = 1`; no emcee burn-in or autocorrelation logic is applied.
    - `sampler_diagnostics` holds the R-hat, ESS, MCSE, divergence, tree-depth and E-BFMI results and the gates; a warning lists failed gates. The per-draw fields go to `nuts_fields.npz`.
    - The best sampled point replaces the MLE only if better, as with emcee.
  - Every payload carries `numerics`: backend, dtype, device, `jax_enable_x64`, versions, config fingerprint, sampler and NUTS settings. Sampler payloads add `sampler` and `chain_axes`. `restore_results` treats products without these fields as emcee.
- **`validate_jax_baseline`:** accepts mocks and forecasts on the same measurements (`<label>@DESIY1_QMLE3`, `<label>@Karacayli2022`). Only the data vector differs; the T10 mock check verifies it.
- **`CompiledResiduals.evaluate_batch`:** slim compiled batch posterior (log posteriors, blobs, support, chi2).
- **`scripts/data/data_sampler.py`:**
  - Sets `JAX_ENABLE_X64=1` and one host CPU device per core minus 2 before JAX is imported. JAX is never imported for a NumPy run.
  - `refresh_backend_settings`: when sampling from a saved minimizer result, takes `numerical_backend`, `sampler` and `nuts` from the current defaults and the run YAML (as for `mcmc`), and records them in the saved configuration.
  - `--test` also shortens NUTS (10 warmup + 20 draws).
- **Fix in passing:** `Fitter._finish_chain` crashed (`int(NaN)`) when every autocorrelation time of a short chain was NaN. `--test` triggered it for NumPy and JAX emcee alike, so the bug predates this work. There is now no burn-in floor without a finite tau.
- **Docs:** `docs/workflow.rst` (new "Numerical backend and sampler" section; the minimizer description now says least squares plus the Nelder–Mead check), `docs/numerical_backends.rst` (T9) and `cup1d/inference/CLAUDE.md`.
- **Not applicable:** "post-sampling best-point minimization". cup1d runs none after sampling; the sampler's best point replaces the MLE only if better, with the same rule for both samplers.

## Acceptance checks

| Check | Result |
| --- | --- |
| `JAX_ENABLE_X64=1 pytest -q tests/test_jax_api.py` (2 cores) | 2 passed, 704 s. Details below the table. |
| `data_sampler.py configs/hires/hires_forestflow_jax_nuts.yaml --stage sample --test --path_out <scratch>` | Passed (2 min 32 s, peak RSS 2.2 GB). The minimizer ran with JAX (LSQ 33 steps, 13 Jacobians; chi2 785.43). NUTS: 4 chains × (10 + 20) in 38 s, chain method `parallel`. Saved, then chain products and all plots written. The diagnostics (R-hat 2.87, 80 divergences) are expected from 20 draws and are reported. |
| `data_sampler.py configs/hires/hires_forestflow_jax.yaml --stage sample --test` | First run **failed**: `ValueError: cannot convert float NaN to integer` in `_finish_chain`. The NumPy backend fails the same way on the same chain (NaN tau for 44 of 53 parameters, against 42 with JAX). After the fix, the rerun from the saved minimizer result passed: 530 walkers × 30 steps in 36 s, products and plots written. |
| `python scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify` | First run **failed** (`baseline resolved_config changed`): the new keys `numerical_backend`, `sampler` and `nuts` are part of every resolved configuration. The frozen manifest was not refreshed. The check now drops those three selection keys from the comparison (`SELECTION_KEYS`); every other setting, the covariance and the stage hashes are compared as before. Passed: chi2 `802.2335942886596`. |
| `JAX_ENABLE_X64=1 pytest -q` in cup1d (14 cores) | 29 passed, 6 warnings (the known two plus the expected frozen-configuration and NUTS-gate warnings of `test_jax_api.py`), 403 s. |

`tests/test_jax_api.py` checks:
- **Defaults and paired YAMLs:** omitted settings give NumPy + emcee. The paired YAMLs differ from the baseline only in `numerical_backend`, `sampler`, `nuts` and `out_folder`. `sampler: nuts` with NumPy raises an error.
- **JAX backend:** the initial chi2 is 802.2335942886596 (rtol 1e-12).
- **Compiled emcee batch posterior against NumPy,** 12 points (admitted and rejected): identical floors for rejected rows, `|Δ ln P| < 1e-5` otherwise, blobs within rtol 1e-10 (NaN placeholders included).
- **Minimizer:** a run with JAX Jacobians (`njev > 0`) is saved with `numerics` (jax, float64, x64, CPU device) and reloads through `from_results` with the JAX backend and the same chi2.
- **NUTS:** 2 chains × (10 + 6) draws.
  - Shapes `(6, 2, 53)`, `(6, 2)` and `(6, 2, 2)`; `lnprob` equals `Fitter.log_prob` (1e-5).
  - Diagnostics and gates are stored; `sampler: nuts`, `chain_axes`, `chain_burn_in = 0`, `chain_thin = 1`.
  - The chain reloads identically; `nuts_fields` is restored; `PosteriorSamples.from_cup1d_folder` reads 12 samples.
- **Old products:** a sampler payload with the new fields removed reloads as an emcee chain.
