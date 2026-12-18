@AGENTS.md

# cup1d map for Claude

Cosmological inference from the Lyman-alpha 1D flux power spectrum (P1D): DESI DR1 (and other) P1D data are compared with an emulated model (LaCE GP or ForestFlow GP), with IGM histories, metal/HCD contaminants and resolution nuisances, through a Gaussian likelihood, then minimized (Nelder-Mead) and sampled (emcee). Compressed results are `Delta2_star`, `n_star` (blinded). Sibling repos: LaCE (cosmology, archives, GP emulator), ForestFlow (P3D emulator), lya_interface (Cobaya route that imports cup1d internals; see `cup1d/theory/CLAUDE.md`).

## Layout
- `cup1d/configuration/` Args: YAML defaults + overrides, derived nodes/covariance factors.
- `cup1d/p1ds/` data readers (`observations/`), mocks/forecasts (`synthetic/`), `set_p1d` factory, smooth-P1D cache.
- `cup1d/emulator/` `Emulator` wrapper (`lace_mpg`, `lace_nyx`, `forest_mpg_gp`), `TrainingDomain` hull, archives.
- `cup1d/theory/` `Theory` (cosmology -> emulator inputs -> P1D), `set_theory`, projection + prediction contract.
- `cup1d/models/` IGM histories, contaminants (metals, HCD), resolution, `observation.py` (observed-P1D formula).
- `cup1d/likelihood/` `Likelihood` (covariance, rebinning, priors, log prob), `ExternalP1DLikelihood`, parameter dicts.
- `cup1d/inference/` `Analysis` orchestrator, `Fitter` (unit cube, minimizer, emcee, save/restore), ICs, curvature.
- `cup1d/postprocessing/` plots/tables/chain products from saved results.
- `cup1d/utils/` rebinning, blinding, batch columns (`batch.py`), otypes, IC paths (`ic_files.py`), `warn_once`, MPI only in multi-task launches (`mpi.py`: `get_comm()`, never `from mpi4py import MPI`). Outputs: a relative `out_folder` resolves against `get_output_root()` (`$CUP1D_OUTPUT_ROOT`, else `$SCRATCH/out_DESI_DR1`); `chain_N` folders appear only when something is saved.
- `configs/` YAML: `cm2026/` (defaults, baseline, `variations/`), `forecasts/`, `mocks/`, `hires/` (DR1 + hires data selections, `variations/` on top of `hires_forestflow.yaml` via `base_config`; the model baseline is in the defaults), published DR1 configs pinned by `base_config: cm2026/dr1_paper_model.yaml`, `tan2026/`, `desi_dr1_tests/`.
- `data/` committed assets: `p1d_measurements/`, `ics/` (auto-loaded initial conditions), `hull/`, `blinding_dr1.npy`, `planck_linP_chains/`.
- `scripts/data/data_sampler.py` CLI run; `scripts/create_{global,at_a_time}_initial_conditions.py`; `scripts/configs/generate_cm2026.py`; `scripts/nersc/` Slurm launchers.
- `scripts/validation/<topic>/` self-contained validation studies (configs, scripts, Slurm jobs, README with results).
- `notebooks/` Jupytext `.py`: `tutorials/` (dr1, forecast, mock, cobaya_likelihood), `validation/`.
- `docs/roadmap_dr1_hires.md`: plan and status of the DR1 + high-resolution paper; update it as items are done.
- `docs/lessons_learned.md`: dated notes of what was tried, measured and decided (read before reopening a design question; add to it).
- `docs/remaining_tests.md`: agreed tests not done yet (move them to lessons_learned when done).
- `docs/problems.md`: bugs and problems of the 4 packages, open and fixed. Every bug or problem found while reading or running code goes there (even if not fixed now).
- `docs/` read first for design questions: `architecture.rst`, `workflow.rst`, `configuration.rst`, `likelihood_evaluation.rst`, `conventions.rst`, `plotting.rst`, `external_p1d.rst`.

## Typical run
1. `Args.from_yaml(path, synthetic=False)` / `Args.from_variation(name)` / `Args.from_baseline()`.
2. `Analysis(args)`: `set_emulator` -> `set_free_likelihood_parameters` -> (synthetic data only: `set_theory(..., fid_or_true="true")`) -> `set_p1d` per `data_label` -> `set_theory` (fiducial, one CAMB run) -> `Likelihood` -> `Fitter`. MPI: rank 0 builds emulator and data, sends to others.
3. `analysis.run_minimizer(analysis.fitter.sampling_point_from_parameters())` -> `minimizer_results.npy` (+ frozen `Args.to_config()`).
4. `analysis.run_sampler()` -> `chain.npy`, `blobs.npy`, `lnprob.npy`, `sampler_results.npy`, `emcee_chain.h5`.
5. `Analysis.from_results(file)` -> `cup1d.postprocessing` (`MinimizerPlotter`, `PosteriorSamples.from_cup1d_folder`, `PosteriorPlotter`, `plot_p1d`).
- CLI: `python scripts/data/data_sampler.py <yaml | variation | None> --stage {all,minimize,sample,plot} --path_out DIR [--test]`; recipe in `scripts/data/HOWTO_baseline.md`.
- Every `Analysis(...)` with `create_output=True` (default) creates a new `<out_folder>/chain_N`; `out_folder` is usually relative (to the cwd). Use `create_output=False` when only exploring.
- Building an `Analysis` loads the emulator, emulator covariance and runs CAMB: much slower than the unit tests.

## Tests
- `python -m pytest -q` (about 30 s, `lace` env): two `external_model` tests (need the LaCE model bundle; they skip without it).
- `tests/test_dr1_tutorial.py`: DR1 baseline chi2 vs the stored reference, and the minimizer-results round trip (save, then `Analysis.from_results` rebuilds the same config and chi2).
- `tests/test_forecast_truth.py`: `configs/forecasts/DESIY1_QMLE3_mpgcen_lace_mpg_hcdsq.yaml` (fit metal null amplitudes set to the truth's -20) has chi2 < 1e-6 at the truth.

## Configuration in one breath
- Defaults: `configs/cm2026/cm2026_defaults.yaml` (general, every kind of run) plus layers that only add options: `cm2026_synthetic_layer.yaml` (forecasts and mocks) and `cm2026_mock_layer.yaml` (mocks only); `make_cm2026_defaults(kind)` with kind data / forecast / mock, chosen from the data labels when `synthetic=True` (`args.run_kind`). Read from the repo checkout via `get_path_repo`, so use an editable install.
- User YAML = sparse overrides deep-merged onto the defaults. Unknown top-level key -> `ValueError`; unknown nested key -> warning; `__delete__: [keys]` removes keys.
- `from_variation(name)` = defaults + `cm2026_base.yaml` + `variations/<name>.yaml` (each with its `base_config` chain); `from_yaml(file)` = defaults + that file (+ its `base_config` chain, applied first).
- Details and pitfalls: `cup1d/configuration/CLAUDE.md`.

## Nested CLAUDE.md files (load when you open files there)
`cup1d/configuration/`, `cup1d/p1ds/`, `cup1d/theory/` (also covers `emulator/`), `cup1d/models/`, `cup1d/likelihood/`, `cup1d/inference/`, `cup1d/postprocessing/`.
