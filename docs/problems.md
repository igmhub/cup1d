# Problems

Bugs and problems found while working in the four packages (cup1d, LaCE,
ForestFlow, lya_interface), to be fixed one by one. Add every problem found
when reading or running code, even if not fixed at once: date, repo, where,
what goes wrong (how it shows up), status. When fixed, move it to "Fixed" with
the commit. Design questions and measurements go to `lessons_learned.md`,
planned tests to `remaining_tests.md`.

## Open

| # | found | repo | where | problem | notes |
|---|---|---|---|---|---|
| 1 | 2026-12-07 | cup1d | `models/igm/base_igm.py` `process_igm` | minimum z taken over all z, including the 0 padding of the Nyx `IGM_histories.npy`, so it does not extrapolate below z = 2.2 | Nyx history labels (e.g. `nyx_central`) cannot be `true_igm`; the true theory from z = 2.0 fails |
| 2 | 2026-12-07 | cup1d / LaCE | `_TRAINING_SETS`, `set_archive` | `lace_nyx` training set "models_Nyx_Sept2025_..." becomes `models_Nyx_models_Nyx_....hdf5` (prefix twice), which does not exist | Nyx version must be given without "models_Nyx_" |
| 3 | 2026-12-07 | LaCE | `get_training_data` | `val_scaling` handling reported wrong | reported by an agent, not checked in detail |
| 4 | 2026-12-07 | ForestFlow | leave-one-out loader | l1O loader broken | needed for the emulator-error test (`remaining_tests.md`) |
| 5 | 2026-12-07 | cup1d | some P1D readers | no `cov_stat` | |
| 6 | 2026-12-07 | lya_interface | example YAMLs | stale (old keys) | Cobaya route parked for now |
| 7 | 2026-12-07 | cup1d | `configs/hires/hires.yaml` (lace_mpg) | Karacayli2022 bins up to kmax_ikms 0.07 reach 4.37-5.43/Mpc, above the lace_mpg limit 4.25/Mpc: the config fails | lower kmax for lace_mpg, or no lace_mpg with hires |
| 8 | 2026-12-07 | cup1d | DR1+hires baseline chain_1 | emcee not converged | hope: driven by HCD (log amplitudes); check with the HCD validation |
| 9 | 2026-12-07 | cup1d | synthetic null contaminants | the fit fiducial of the log metal amplitudes (f_Lya_SiIII, f_Lya_SiII, f_SiIIa_SiIIb) is -10, the true model -20: chi2 at the truth of the noiseless forecasts is 0.097 (1e-11 with -20). Not the HCD: quadratic HCD (s = 0, exact null) leaves it unchanged | quadratic metal amplitudes would give an exact null too |
| 10 | 2026-12-07 | cup1d | `docs/workflow.rst`; `Fitter.run_sampler` docstring | docs drift: walkers at 0.1 x Gauss-Newton sigma (code: `mcmc.init_scale`, default 1.0); docstring says "labels containing 'forest'" (code uses `emulator.batches`) | |
| 11 | 2026-12-07 | LaCE | `lace_mpg` (CH24_mpgcen_gpr) GP | d ln P / d n_p changes by ~45% over steps of 0.05 training std in n_p (~0.0013) around mpg_central, and by 5-14% for Delta2_p, kF, gamma: the GP wiggles on scales far below the simulation spacing (short length scales?) | `scripts/validation/emulator_derivatives/`; check the fitted length scales; forest_mpg_gp is smooth |

## Fixed

| found | repo | problem | fix |
|---|---|---|---|
| 2026-12-07 | cup1d | `Likelihood.set_truth`: IGM truth inverted (tau 1, others 0), `np.infty` (gone in NumPy 2), truth indexed with fiducial indices, contaminants missing | truth = fiducial coefficients with the true cosmology (IGM NaN when histories differ); see commit "truth" |
| 2026-12-07 | cup1d | results files did not store the truth of mocks/forecasts | `truth` and `truth_chi2` in `minimizer_results.npy` / `sampler_results.npy` |
| 2026-12-07 | cup1d | `cm2026_synth_defaults.yaml` lacked `initial_sampling_values`: `data_sampler.py --stage minimize` crashed on every mock/forecast | key added |
| 2026-12-07 | cup1d | `data_sampler.py` loaded mock YAMLs with observational defaults | `Args.from_yaml(synthetic=None)` auto-detects mock labels |
| 2026-12-07 | cup1d | analytic marginalization 4x slower than sampling | one stacked emulator call (`lessons_learned.md`) |
| 2026-12-07 | cup1d | `hull_margin` cannot grow the hull along one input: scaling one axis of a tilted (z-correlated) pairwise hull does not contain the original | `hull_extend` (shifted copies of the training points) |
