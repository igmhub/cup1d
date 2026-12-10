# Mock recovery figures (posteriors minus truth)

DR1-paper style figures of the production chains: each run's 68/95% Delta2_star-n_star contours relative to
its own truth, in absolute units and in the forecast sigma, plus the posterior-mean shifts.
Code: `cup1d.postprocessing.MockRecoveryPlotter` (star parameters read from `emcee_chain.h5`, all
post-burn-in steps thinned to ~1000 per walker; getdist kernel density, 0.3 sigma). Chains still running
are skipped: rerun as they finish, and add new groups to `GROUPS` in `plot_mock_recovery.py`.

    python scripts/validation/mock_recovery/plot_mock_recovery.py      # -> $SCRATCH/mock_recovery

Groups: `forecasts` (DR1 + hires forecast, with nyx_central's cosmic variance x1 / x4, emulator error x2),
`mocks` (mpg_central, mpg_seed). The grey contour in both is the DR1 + hires forecast.

## Results (2026-12-10)

Shifts of the posterior mean in the forecast sigma (0.0432, 0.0381); steps/tau 10-11 for all.

| run | Delta2_star | n_star | sigma(Delta2_star) | sigma(n_star) |
|---|---|---|---|---|
| DR1 + hires forecast | +0.21 | +0.08 | 0.0432 | 0.0381 |
| cosmic variance x1 | +0.29 | -0.02 | 0.0436 | 0.0400 |
| cosmic variance x4 | +0.25 | -0.03 | 0.0454 | 0.0389 |
| emulator error x2 | +0.38 | -0.10 | 0.0437 | 0.0407 |
| mpg_central | +0.27 | +0.11 | 0.0428 | 0.0376 |
| mpg_seed | +0.53 | -0.00 | 0.0431 | 0.0372 |

The +0.2 sigma of the noiseless forecast itself is a projection effect (skewed Delta2_star posterior, mean above
the peak), not a bias of the model.
