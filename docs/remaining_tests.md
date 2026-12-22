# Remaining tests

Tests and side studies agreed but not done yet. Move an item to
`docs/lessons_learned.md` (what was measured and decided) when it is done;
put the scripts in `scripts/validation/<topic>/`.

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

## DR1hires_A_mpg7a validation

- [ ] Retrieve and archive the mpg7a weights, matching leave-one-out covariance,
  and CMA-ES optimizer results from NERSC. Verify round-trip reconstruction.
- [ ] Verify on the originating simulation system that the archived Puchwein
  UVB table matches the file used for mpg_reio.
- [ ] Run mpg7a forecast truth end to end and verify simulation IGM inputs.
- [ ] Calibrate the P1D Arinyo discrepancy using additional independent seeds.
  Run raw and seed-subtracted covariance variations with a zero-mean model
  discrepancy. Revisit a mean correction only with more simulations.
- [ ] Push the current accepted mpg7a IGM hull through the GP to calibrate a
  joint prior for direct Arinyo. Compare with the available coefficient ranges.
- [ ] Validate the CGAN average with the matching Nyx archive and run the
  configuration manifest on NERSC after the forward checks.
- [ ] Rebuild the exact historical CM26 data, weights, priors and numerical
  implementation and isolate differences with the analysis ladder.
- [ ] Run independent cosmological recovery and coverage tests on NERSC.
