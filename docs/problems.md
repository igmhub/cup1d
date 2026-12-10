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
| 16 | 2026-12-08 | cup1d | `scripts/validation/cosmic_variance` | the Gaussian cosmic variance treats box modes as independent, but at k > 1/Mpc nyx_seed is coherently 0.3-0.6% above nyx_central at every z and in all 3 axes (7-14 sigma for independent modes); the smoothed seed - central difference gives chi2 154 / 187 in the 5 / 10 leading eigenmodes of 2 C_CV. The seeds also need a 0.7-1.5% different tau rescaling (`val_scaling`) at every z | box-wide: nonlinear response of small-scale power to the few large-scale box modes and/or the tau rescaling; add a rank-one amplitude term (~0.4% per box). Archive: same cosmology, T0 and gamma equal to 0.05%, but nyx_seed raw tau 1.5% (z = 2.2) to 0.65% (z = 4.6) higher, smoothly in z: possible setup difference in the nyx_seed run (resolution, z_init, IC code, UVB); ask for both run parameter files |
| 17 | 2026-12-10 | cup1d | `likelihood.get_p1d_kms` | `get_p1d_kms()` with `parameters=None` fails in the rebinning ("expected 11 redshift predictions for nyx_central@DESIY1_QMLE3; got 2"): the empty parameter columns do not give a batch of one. Passing the point explicitly works. |
| 18 | 2026-12-10 | LaCE | `lace/cosmo/labeled_cosmologies.py` `_accel2` | **ACCEL2 truth amplitude.** The σ8 fix (LaCE 3301009) gives truth Δ²★ 0.3589, against the Nyx archive's `Delta_star_lace` 0.3531 (1.7%, 0.14σ): check the ACCEL2 run parameters (σ8, h, Ωm) against its paper. | Sherwood fixed (0.3587 vs archive 0.3585). |
| 21 | 2026-12-10 | cup1d | `postprocessing/emulator_priors.py` `EmulatorPriorPlotter._RANGES` | Hard-coded As–ns ranges (MPG ns 0.692–1.275, As 1.03–3.44e-9) are not the priors the fits use: `parameter_bounds` of a forest_mpg_gp run give ns 0.842–1.098, As 1.09–3.29e-9 (training range x1.25, `cosmo_prior_expansion`). Its prior plot is about twice too wide in n_star | Read the bounds from the run (`parameter_bounds`, as `posterior.star.star_prior_regions` does) or from `Theory.set_cosmo_priors` |
| 22 | 2026-12-10 | ForestFlow | `archive/gadget_archive.py` `GadgetArchive3D.get_testing_data` | `get_testing_data("mpg_18")` (any hypercube box) fails in `add_Arinyo_minimizer_indiv` with IndexError (legacy `Arinyo_min` matched by list position against a file that does not cover the box); works for mpg_central. `get_training_data(label)` gives the same snapshots with `arinyo_fixp3d` | Skip the legacy `Arinyo_min` attachment when its file does not match, or drop it |
