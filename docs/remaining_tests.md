# Remaining tests

Tests and side studies agreed but not done yet. Move an item to
`docs/lessons_learned.md` (what was measured and decided) when it is done;
put the scripts in `scripts/validation/<topic>/`.

## Emulator error estimate vs leave-one-out (lace_mpg)

Done for forest_mpg_gp (`lessons_learned.md`, 2026-12-09: the GP predictive
variance is not calibrated, the l1O covariance stays). Still open: the same check
for lace_mpg (its GP predicts P1D directly, so the per-output problem of the
Arinyo GP does not apply). If the position-dependent idea is taken up: rescale
the l1O covariance by sigma_GP(x) / sigma_ref and keep `include_logdet` on,
otherwise the chain is pulled to where the errors are large.

## GP extrapolation with a linear mean

The derivative test (`scripts/validation/emulator_derivatives/`) shows the
emulators keep responding smoothly across `hull_extend`. To keep the
derivatives near-constant further out, train the GPs with a linear mean
function (or a linear kernel term), so that far from the training points the
prediction follows the linear trend instead of the mean. Then: l1O of the
extreme simulations to see whether it extrapolates better than today.

## Mocks and forecasts (DR1 + hires paper, step 2 of the roadmap)

- Forecasts at the emulator centre (mpg_central): FF on DR1, FF on
  DR1 + hires, lace_mpg on DR1 (`configs/forecasts/`). Chi2 at the truth
  must be ~0; the minimizer must recover the truth.
- Simulation mocks on DR1 + hires (`configs/mocks/<sim>/`): mpg_central,
  mpg_seed, nyx_central, nyx_seed, accel2 (lace_mpg cannot reach the hires
  kmax). Validate cosmology and, where the truth exists
  (`analysis.data[label].testing_data`), the IGM.

## HCD parametrization

- Analytic marginalization vs sampled linear amplitudes
  (`scripts/validation/hcd_analytic_marg/`): stages 1-3.
- Square-root parametrization A = s^2, s >= 0 (prior ~A^(-1/2)): positive,
  nearly linear, no pile-up at very negative log amplitudes.

## Known bugs

See `docs/problems.md`.
