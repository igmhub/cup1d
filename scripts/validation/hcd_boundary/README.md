# n_star bias from the HCD amplitude boundary

30000-step chains with null contaminants as truth, second half, regression of
n_star on the 14 square amplitudes (`amplitude_regression.py <chain_dir>`):

| chain | n_star shift | from HCD | from metals | n_star at A = 0 |
|---|---|---|---|---|
| forecast DR1 | +1.76 sigma | +1.71 | -0.07 | +0.04 sigma |
| forecast DR1 + hires | +1.64 | +2.04 | -0.02 | -0.30 |
| mpg_central | +1.52 | +1.95 | -0.05 | -0.31 |
| mpg_seed | +1.66 | +1.85 | -0.05 | -0.05 |
| nyx_central | +1.36 | +1.78 | +0.05 | -0.38 |

The 8 HCD amplitudes sit at their prior edge A >= 0 in the truth, so their
marginals are pushed to A > 0; each is positively correlated with n_star.
Chains: `$SCRATCH/forecasts_sq/...`, `$SCRATCH/mocks_ff_smooth/...`,
`$SCRATCH/mocks_ff_cv3/...` (`global_opt/forest_mpg_gp/chain_1`).
