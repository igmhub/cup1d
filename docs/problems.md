# Problems

Bugs and problems found while working in cup1d, LaCE and ForestFlow
(lya_interface is parked: everything runs within cup1d), to be fixed one by one. Add every problem found
when reading or running code, even if not fixed at once: date, repo, where,
what goes wrong (how it shows up), status. Only open problems are listed: when
one is fixed, delete its row (the commit message records the fix). Work that
simply has to be done (runs, checks, convergence) is not a problem: it goes to
`next_steps.md`. Design questions and measurements go to `lessons_learned.md`,
planned tests to `remaining_tests.md`.

## Open

| # | found | repo | where | problem | notes |
|---|---|---|---|---|---|
| 13 | 2026-12-08 | LaCE (Nyx archive Sept2025_include_Nyx_fid_rseed) | Nyx simulations | **nyx_seed z = 3.8:** P1D 2.6% above nyx_central for k < 3/Mpc (all other z agree to < 0.5%), `val_scaling` 1.50 (neighbours 1.07-1.14), T0 and gamma copied from z = 3.6, no kF at any z. **nyx_central z = 3.0:** mF 1.3% below the smooth trend (seed 0.6561, central 0.6477) and P1D 1.6% below nyx_seed at 1 < k < 3/Mpc; kF NaN at z = 2.4, 3.6, 5.4. **nyx_3 z = 3.6:** mean flux 52% below nyx_3_ic (other z: +1 to +11%, smooth), T0 and gamma NaN, P1D 49% above nyx_3_ic (found 2026-12-09 in `scripts/validation/nyx_ic_correction`; excluded from the IC-correction fits) | None of these simulations trains ForestFlow. nyx_seed z = 3.8 worked around in its configs with `mock_replace_z: [3.8]` (interpolated from z = 3.6 and 4.0); the archive itself is not fixed |
| 20 | 2026-12-18 | cup1d + ForestFlow (forest_mpg_gp) | DR1+hires and DR1 forest_mpg chains (`DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_3`, `DESIY1_QMLE3/DESI_only/forest_mpg_gp/chain_3`) | **IMPORTANT. Two blobs in Delta2_star:** the posterior has a main mode and a second mode at higher Delta2_star (+0.07, ~1.3 sigma; DR1+hires weight 0.21, DR1 0.67). The modes are two IGM solutions separated by gamma_1 (~1.15 vs ~0.95; tau_eff_1-3, sigT_1 also differ); every walker visits both. With lace_mpg the same two IGM modes give almost the same Delta2_star. The main forest_mpg mode sits at training edges: n_p at or below the training minimum (inside the hull_extend region; 58-83% of samples per z outside the un-extended hull) and gamma_0, gamma_1 stopped by a hull wall near 1.2. Result: skewed Delta2_star, mean ~1 sigma above the best fit, chain width 1.6x the Hessian. | Diagnosis in lessons_learned 2026-12-18; artifact "Two Delta2_star blobs (forest_mpg)". Suspects: emulator mapping gamma -> Arinyo near the training edges; the hull extension. Next: hull_extend-off chain, Arinyo coefficients derived per sample, ForestFlow phase 0 |
