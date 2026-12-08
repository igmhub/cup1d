# Problems

Bugs and problems found while working in the four packages (cup1d, LaCE,
ForestFlow, lya_interface), to be fixed one by one. Add every problem found
when reading or running code, even if not fixed at once: date, repo, where,
what goes wrong (how it shows up), status. Only open problems are listed: when
one is fixed, delete its row (the commit message records the fix). Design questions and measurements go to `lessons_learned.md`,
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
| 10 | 2026-12-07 | cup1d | `docs/workflow.rst`; `Fitter.run_sampler` docstring | docs drift: walkers at 0.1 x Gauss-Newton sigma (code: `mcmc.init_scale`, default 1.0); docstring says "labels containing 'forest'" (code uses `emulator.batches`) | |
| 11 | 2026-12-07 | LaCE | `lace_mpg` (CH24_mpgcen_gpr) GP | d ln P / d n_p changes by ~45% over steps of 0.05 training std in n_p (~0.0013) around mpg_central, and by 5-14% for Delta2_p, kF, gamma: the GP wiggles on scales far below the simulation spacing (short length scales?) | `scripts/validation/emulator_derivatives/`; check the fitted length scales; forest_mpg_gp is smooth |
| 12 | 2026-12-08 | cup1d / LaCE | `configs/mocks/nyx_seed`, Nyx archive `Nyx_fid_rseed` | nyx_seed mock fails with forest_mpg_gp (DR1: Delta2_star +4.5 sigma, n_star +7.3 sigma; DR1+hires +3.6 / +6.3), while nyx_central, same cosmology and IGM, recovers within 0.6 sigma; chi2 at the truth 398/477 | suspect the mock (P1D or truth label) rather than the emulator; check the nyx_seed P1D against nyx_central |
| 13 | 2026-12-08 | LaCE (Nyx archive Sept2025_include_Nyx_fid_rseed) | `Nyx_fid_rseed` (nyx_seed) snapshot z = 3.8 | P1D 2.6% above nyx_central at z = 3.8 for k < 3/Mpc (all other z agree to < 0.5%); `val_scaling` 1.50 (neighbours 1.07-1.14); T0 and gamma copied from z = 3.6; no kF at any z | candidate for the nyx_seed bias (#12); worked around in the nyx_seed configs with `mock_replace_z: [3.8]` (interpolated from z = 3.6 and 4.0); the archive itself is not fixed |
| 14 | 2026-12-08 | LaCE (Nyx archive) | `nyx_central` snapshot z = 3.0 | mF 1.3% below the smooth trend (seed 0.6561, central 0.6477) and P1D 1.6% below nyx_seed at 1 < k < 3/Mpc; kF NaN at z = 2.4, 3.6, 5.4 | |
| 15 | 2026-12-08 | cup1d | forecast chains (`forecasts_sq`) | chains of job 62873315 started over the whole prior of the square amplitudes (Gauss-Newton curvature 0 at s = 0) and never converged; deleted | new chains with `init_max_sigma` / `init_region_prob`: debug check job 62897007 (pending, debug partition down), then `run_forecast_chains_long.sh` |
| 16 | 2026-12-08 | cup1d | `scripts/validation/cosmic_variance` | the Gaussian cosmic variance treats box modes as independent, but at k > 1/Mpc nyx_seed is coherently 0.3-0.6% above nyx_central at every z and in all 3 axes (7-14 sigma for independent modes); the smoothed seed - central difference gives chi2 154 / 187 in the 5 / 10 leading eigenmodes of 2 C_CV. The seeds also need a 0.7-1.5% different tau rescaling (`val_scaling`) at every z | box-wide: nonlinear response of small-scale power to the few large-scale box modes and/or the tau rescaling; add a rank-one amplitude term (~0.4% per box). Archive: same cosmology, T0 and gamma equal to 0.05%, but nyx_seed raw tau 1.5% (z = 2.2) to 0.65% (z = 4.6) higher, smoothly in z: possible setup difference in the nyx_seed run (resolution, z_init, IC code, UVB); ask for both run parameter files |
