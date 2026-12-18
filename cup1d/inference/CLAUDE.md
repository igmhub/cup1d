# cup1d/inference

## Modules
- `analysis.py` `Analysis`: builds emulator -> data -> theory -> `Likelihood` -> `Fitter` (see root CLAUDE.md for the order). MPI-aware: rank 0 builds emulator/data and `comm.send`s them.
  - `run_minimizer(p0, ...)`: rank 0 runs `Fitter.run_minimizer(estimate_errors=False)`, saves (`_save_fit`), optionally `estimate_mle_errors` and saves again, then sends `mle_cube` to all ranks.
  - `run_sampler(pini=None, zmask=None, vectorize=None)`: all ranks; `pini` defaults to `fitter.mle_cube`; rank 0 calls `save_sampler_results`.
  - `from_results(file, config_path=None, **opts)`: rebuild from the frozen `args` in `minimizer_results.npy`/`sampler_results.npy` (warns via `_warn_if_yaml_changed` if the YAML now resolves differently), `create_output=False`, then `Fitter.restore_results`.
  - `save_global_ic(fname=None)`: MLE -> `data/ics/<data>_<emu>[_<variation>]_ic_global.npy` (per-family `z`, `val`, `otype`; `As`/`ns` as `{'val': x}`).
- `fitter.py` `Fitter`: the only place that knows the unit cube.
  - Coordinates: `sampling_point_from_parameters`, `point_to_unit_cube`, `parameters_from_sampling_point(s)`, `point_from_chain_row`, `value_in_cube`/`value_from_cube`/`error_from_cube`.
  - Objectives: `log_prob`, `minus_log_prob(values, zmask, ind_fix, pfix)`, `log_prob_and_blobs(_batch)`, `get_chi2`.
  - Minimizer: `run_minimizer` -> `admissible_start` (bisect a rejected start toward the IGM-prior centre / cube centre) -> `minimize.nelder_mead_restarts` -> `set_mle`.
  - Errors: `estimate_mle_errors(method=auto|exact|gauss_newton|finite_difference|hybrid)`; `auto` (default) = exact JAX Hessian (`CompiledResiduals.hessian`), Gauss-Newton with NumPy, using `curvature.p1d_gauss_newton` or `compute_hessian.get_hessian(_rows)`; flat priors added as curvature 12 in cube units (`errors.flat_prior_curvature`).
  - Sampler: `run_sampler` -> `get_initial_walkers` (Gaussian, `init_scale^2` x Gauss-Newton cube covariance with each spread capped at `init_max_sigma`, else uniform ball `init_rms`, reflected into the cube; `_admissible_walkers` redraws walkers outside the `init_region_prob` region of the posterior) -> `_finish_chain` (burn-in: `burn_in_min_tau` (3) x tau, tau of the second half then of the kept chain; thinning; diagnostics; the used burn-in and thinning are saved as `chain_burn_in` / `chain_thin` in sampler_results and restored; also `reload_chain` from emcee_chain.h5) -> emcee (proposal `mcmc.moves`: "stretch" default or "de" = DEMove only; emcee's DESnookerMove is biased, never use it; `data_sampler.py --moves`) with optional HDF5 backend/resume, convergence checks (`sampler_diagnostics`, `thin_from_tau`), MPI via `_distributed_log_prob` / `_serve_walkers`.
  - Products: `save_minimizer_results`, `save_sampler_results`, `restore_results`, `get_chain`, `get_all_params`, `get_best_fit`, `near_prior_bounds`, `training_hull_report`.
- Backends/samplers (YAML `numerical_backend: numpy|jax`, `sampler: emcee|nuts`, `nuts:`): `Fitter.set_numerical_backend` (jax: `compiled_residuals` = `cup1d.numerics.minimize.CompiledResiduals`, exact LSQ Jacobians, joint-covariance Gauss-Newton, compiled emcee batch posterior `_jax_log_prob_and_blobs_batch`), `Fitter.run_nuts` (NumPyro; chain stored `(draw, chain, n)`, `sampler_name`, `nuts_fields`, `numerics` metadata in every payload). NUTS fails its gates on the DR1+hires baseline (hull wall; `docs/numerical_backends.rst`).
- `numpyro_sampler.py` NumPyro NUTS on the unit cube (`run_nuts`, `LikelihoodNuts`, `summarize`, `gates`, rank R-hat/ESS).
- `minimize.py` `nelder_mead_restarts`, `RestartResult`, `INFERENCE_DEFAULTS`, `inference_setting(args, section, name)` (YAML value else default). Shared with lya_interface.
- `emcee_backend.py` `BufferedHDFBackend`: emcee HDFBackend that keeps steps in memory and writes every `mcmc.h5_flush_every` steps (and at the end / on SIGTERM, from `Fitter.run_sampler`); same file as emcee's.
- `curvature.py` Gauss-Newton curvature from P1D Jacobians (`P1DBlock`, `p1d_blocks`: one joint block for data sets correlated by `joint_cov_P1D_kms` (DESI x hires emulator error), else per data set; `p1d_gauss_newton`); works for `Likelihood` and `ExternalP1DLikelihood`.
- `compute_hessian.py` finite-difference Hessian (`get_hessian`, `get_hessian_rows`).
- `initial_conditions.py` `generate_global_initial_conditions`, `generate_at_a_time_initial_conditions`, `get_global_ic_path`, `get_at_a_time_ic_path` (used by `scripts/create_*_initial_conditions.py`).

## Behaviour that matters
- Every `Fitter(create_output=True)` makes a fresh `<rootdir>/chain_N` on rank 0 (`_setup_chain_folder`, race-safe), even if nothing is run. No `rootdir` -> `<repo>/data/chains`.
- `walkers_per_parameter` (`mcmc.n_walkers`, default 10) x ndim walkers, raised to `2*ndim+1` if fewer. `data_sampler.py --n_walkers` is the TOTAL.
- `mcmc.n_steps` is a maximum: the run stops when steps/tau > `converged_steps_over_tau` (checked every `convergence_check_every` after `convergence_first_check`). Burn-in and thinning are adaptive by default (`adaptive_burn_in`, `adaptive_thin`).
- `vectorize` defaults to `like.theory.emulator.batches` (True for LaCE GP, False for ForestFlow). The `run_sampler` docstring still says "labels containing 'forest'": same effect, code is authoritative.
- `mcmc.mpi_ensemble: single` (rank 0 runs emcee, scatters walkers) vs `independent` (one ensemble per rank, files `emcee_chain_rank<r>.h5`). `mcmc.parallel: false` makes the Fitter ignore MPI.
- `mcmc.seed: null` by default -> non-reproducible walkers; the rng is `SeedSequence(seed, spawn_key=(rank,))`.
- `set_mle` only replaces the stored MLE if chi2 decreases (unless `force=True`); replacing it drops stale error estimates. The sampler's best point replaces the minimizer MLE only if better.
- Blinding: `set_mle` blinds `mle_cosmo` (and hides physical `As`/`ns` in prints when blinded); sampler blobs are blinded after the MLE is chosen. Never print or save unblinded star values by default.
- `zmask` must be a single redshift (enforced in the likelihood); multi-z masks are rejected because cross-z covariance would be lost.
- `derived.py`: `derived.npz` of every chain (after sampling, JAX or NumPy): blinded `Delta2_star`, `n_star`, per-z emulator inputs (`Delta2_p`, `n_p` blinded with the same offsets), the 8 Arinyo coefficients, `beta = b_eta f / b_delta`, `growth_rate`, and the same at `z_ref = 2.33` (`*_ref`). `recompute_derived(folder)` redoes it for an old chain (checks the stored star values); `arinyo_samples`.
- `blobs.npy` is dense float `(step, walker, n_blob)` in `fitter.blob_names` order; legacy structured arrays are handled in postprocessing.
- `estimate_errors=True` inside `Fitter.run_minimizer` is avoided by `Analysis` so that a failure in the curvature does not lose the fit.
- Docs drift: `docs/workflow.rst` says walkers start at 0.1 x Gauss-Newton sigma; the code uses `mcmc.init_scale` (default 1.0) x the covariance.

## Tests
End-to-end only: `tests/test_dr1_tutorial.py` (DR1 chi2 + `from_results` round trip), `tests/test_forecast_truth.py` (both `external_model`) or `scripts/data/data_sampler.py ... --test`.
