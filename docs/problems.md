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
| 17 | 2026-12-11 | cup1d | `Fitter._gauss_newton_hessian` (`p1d_blocks`) | the Gauss-Newton curvature whitens each data set with its own covariance block, so the DESI x hires cross-covariance of `joint_cov_P1D_kms` (used by the chi2) is ignored: the curvature (and the Gauss-Newton errors) does not belong to the same likelihood as the chi2 | kept as is for compatibility; `cup1d.numerics.minimize.gauss_newton_hessian(..., joint=True)` gives the consistent version (T7 report compares both) |
| 18 | 2026-12-11 | cup1d | `Fitter._gauss_newton_hessian` finite differences | for a `square` amplitude at its lower prior edge (cube 0, value 0) the one-sided inward difference of an even function gives a spurious curvature O(step) (0.0028 at step 1e-4, 0.028 at 1e-3) where the exact Gauss-Newton term is 0 | the JAX Jacobian gives exactly 0; documented in `tests/test_jax_minimize.py` |
| 19 | 2026-12-11 | cup1d | `scripts/validation/jax/t0_reference.py --verify` | the frozen record is compared with exact float equality, including `joint_covariance.minimum_eigenvalue`; with 14 of 16 threads (`taskset -c 0-13`) LAPACK changes it at 1e-13 relative (and the initial chi2 at 8e-16) and the check fails, while the covariance SHA-256 is unchanged. Passes with the default thread count | thread-count dependent reduction order, not a scientific change; the reference is not refreshed. Run the verification with the default threads, or compare floats with a tolerance |
