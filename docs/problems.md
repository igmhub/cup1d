# Problems

Bugs and problems found while working in the four packages (cup1d, LaCE,
ForestFlow, lya_interface), to be fixed one by one. Add every problem found
when reading or running code, even if not fixed at once: date, repo, where,
what goes wrong (how it shows up), status. Only open problems are listed: when
one is fixed, delete its row (the commit message records the fix). Work that
simply has to be done (runs, checks, convergence) is not a problem: it goes to
`next_steps.md`. Design questions and measurements go to `lessons_learned.md`,
planned tests to `remaining_tests.md`.

## Open

| # | found | repo | where | problem | notes |
|---|---|---|---|---|---|
| 4 | 2026-12-07 | ForestFlow | `forestflow/emulator/loading.py` `load_l1o_emulator` | the l1O GP (`data/gp_emulators/l1O_<sim>.pkl`) and cINN (`forest_mpg_cinn_l1O_*`) bundles are not on disk (gitignored, never kept on NERSC), so no l1O emulator can be loaded; the loader code works (the mpg_central cINN name was fixed 2026-12-08) | the emulator covariance used by cup1d is unaffected (saved matrix `data/covariance/l1O_cov_forest_mpg_gp.npy`, which also stores the per-sim l1O P1D errors); the GP-variance test needs the 31 l1O GPs retrained (notebook `arinyo_gp/04_l1o_validation.py` on a compute node, ALPHA set to the 1e-4 of the full GP, not 1e-2) |
| 5 | 2026-12-07 | cup1d | some P1D readers | no `cov_stat` | |
| 6 | 2026-12-07 | lya_interface | example YAMLs | stale (old keys) | Cobaya route parked for now |
| 13 | 2026-12-08 | LaCE (Nyx archive Sept2025_include_Nyx_fid_rseed) | `Nyx_fid_rseed` (nyx_seed) snapshot z = 3.8 | P1D 2.6% above nyx_central at z = 3.8 for k < 3/Mpc (all other z agree to < 0.5%); `val_scaling` 1.50 (neighbours 1.07-1.14); T0 and gamma copied from z = 3.6; no kF at any z | candidate for the nyx_seed bias (#12); worked around in the nyx_seed configs with `mock_replace_z: [3.8]` (interpolated from z = 3.6 and 4.0); the archive itself is not fixed |
| 14 | 2026-12-08 | LaCE (Nyx archive) | `nyx_central` snapshot z = 3.0 | mF 1.3% below the smooth trend (seed 0.6561, central 0.6477) and P1D 1.6% below nyx_seed at 1 < k < 3/Mpc; kF NaN at z = 2.4, 3.6, 5.4 | |
| 16 | 2026-12-08 | cup1d | `scripts/validation/cosmic_variance` | the Gaussian cosmic variance treats box modes as independent, but at k > 1/Mpc nyx_seed is coherently 0.3-0.6% above nyx_central at every z and in all 3 axes (7-14 sigma for independent modes); the smoothed seed - central difference gives chi2 154 / 187 in the 5 / 10 leading eigenmodes of 2 C_CV. The seeds also need a 0.7-1.5% different tau rescaling (`val_scaling`) at every z | box-wide: nonlinear response of small-scale power to the few large-scale box modes and/or the tau rescaling; add a rank-one amplitude term (~0.4% per box). Archive: same cosmology, T0 and gamma equal to 0.05%, but nyx_seed raw tau 1.5% (z = 2.2) to 0.65% (z = 4.6) higher, smoothly in z: possible setup difference in the nyx_seed run (resolution, z_init, IC code, UVB); ask for both run parameter files |
