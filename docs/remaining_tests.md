# Remaining tests

Tests and side studies agreed but not done yet. Move an item to
`docs/lessons_learned.md` (what was measured and decided) when it is done;
put the scripts in `scripts/validation/<topic>/`.

## Emulator error estimate vs leave-one-out (ForestFlow, and lace_mpg)

Question: should the emulator covariance depend on the position in parameter
space (the GP predictive variance) instead of the default leave-one-out (l1O)
error used today?

1. First check that the GP variance is a good error estimate: in the l1O
   runs, compare the GP predicted variance of each left-out simulation with
   its actual l1O error (distribution of error / predicted sigma: should be
   ~N(0, 1), also as a function of the distance to the training centre).
2. Only if it is calibrated, compare its size across parameter space with
   the l1O error, and consider a position-dependent emulator covariance.
3. Caveat: a covariance that grows away from the centre lowers chi2 and the
   ln det term competes; keep `include_logdet` on in that case, otherwise
   the chain is pulled to where the errors are large.

Related: ForestFlow's l1O loader bug (reported by an agent, not fixed).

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
