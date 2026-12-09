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

## Dependence on the amplitude prior (importance reweighting)

A flat prior on a parametrization is a prior on A: flat in s with A = s^2 is
p(A) ~ A^-1/2 (current); log amplitudes (exp otype, DR1 paper) are
p(A) ~ 1/A; linear amplitudes are flat in A. Reweighting the second half of
the DR1 + hires forecast chain to p(A) ~ A^-alpha on the 8 HCD amplitudes
(`prior_reweight.py <chain_dir>`; posterior mean n_star, truth -2.2968):

| alpha | prior | n_star shift | effective samples |
|---|---|---|---|
| 0 | flat in A | +3.12 sigma | 515k of 7.8M |
| 0.25 | | +2.46 | 2.8M |
| 0.5 | flat in s (current) | +1.72 | 7.8M |
| 0.75 | | +0.95 | 16k |
| 1 | flat in log A (DR1 paper) | +0.72 | 46: unreliable; a real log-prior chain would go further toward A = 0 |

The shift follows the prior mass near A = 0. A reparametrization with a flat
prior is a choice of prior on A, so it only moves the shift. The log prior
hides it in null mocks by favouring A ~ 0, which in turn pulls weakly detected
amplitudes of the data to zero (DR1 Table D2: f_sub-DLA,0 = 1.69e-4).

## Realistic contaminant truth (2026-12-09)

`make_dr1cont_configs.py` writes noiseless forecast configs whose metal and
HCD truth is the DR1 best fit (`data/ics/DESIY1_QMLE3_lace_mpg_ic_global.npy`,
nodes z = 2.2, 4.2; Table D2 of arXiv:2601.21432), in the parametrization of
each fit, and the extended training hull for both DR1 and DR1 + hires.

| Data | Fit model | chi2 at truth | best-fit chi2 | n_star - truth |
|---|---|---|---|---|
| DR1 (no hull extension) | LLS only | 993 | 36.6 | -0.048 |
| DR1 | LLS only | 993 | 30.1 | +0.039 |
| DR1 | full (square) | 0 | 0.00 | 0 |
| DR1 + hires | full (square) | 0.0003 | 0.00 | 0 |

Dropping the sub-DLA and DLA classes is ruled out. The full-model chains
(`configs/forecasts/run_hcd_dr1cont_chain.sh`, outputs
`$SCRATCH/forecasts_hcdtest/sq_dr1cont_*`) measure the n_star bias with this
realistic truth: debug chains first, then 30000 steps.

## Predicting the shift from a best fit (`predict_shift.py`, 2026-12-09)

Laplace approximation in the amplitudes A (model linear in A): Gauss-Newton
Hessian at the best fit, converted to A; n_star gradient by finite
differences; n_star = n_true + beta.(A - A_true); <A> by sampling the 14
amplitudes under each prior on A >= 0. Shifts in sigma of the predicted
posterior under that prior.

| Case | flat A | flat s (square) | flat log A |
|---|---|---|---|
| DR1 + hires, null truth: predicted | +3.06 | +2.06 | +1.32 |
| DR1 + hires, null truth: chain (30000 steps, reweighted) | +3.12 | +1.72 | +0.72 (ESS 46) |
| DR1, DR1 truth: predicted | +2.10 | +0.76 | -1.41 |
| DR1 + hires, DR1 truth: predicted | +1.57 | +0.25 | -2.14 |
| DR1 / DR1 + hires, DR1 truth: debug chains (4000 steps) | | +0.2 / +0.2-0.3 | |

Absolute shifts and widths are ~1.5-2x too large in the null test; the
ranking and the size in sigma are right.

Dependence on the true amplitudes (`--scales 0.5 1 2`, n_star shift in sigma):

| Truth | DR1 + hires, square | DR1, square | DR1 + hires, flat A |
|---|---|---|---|
| DR1 values x 0.5 | +0.81 | +1.28 | +2.16 |
| DR1 values x 1 | +0.24 | +0.78 | +1.48 |
| DR1 values x 2 | -0.01 | +0.19 | +1.02 |

The per-amplitude breakdown (printed by the script) shows a cancellation:
amplitudes at zero (sub-DLA z = 2.2, small DLA) push n_star up, amplitudes
measured at 0.3-1 sigma (LLS, large DLA) pull it down through the A^-1/2
weight of square amplitudes. Metals contribute < 0.05 sigma in total.

Real DR1 + hires baseline fit (blinded; `$SCRATCH/baseline_20261208`): the
predicted shift of the n_star marginal from the best fit is +0.15 sigma for
square amplitudes (flat A +1.27, log A -1.69); its debug chain (4000 steps)
has -0.2 to -0.3 sigma. Shifts only, in sigma, to keep the fit blinded.

Forecast with the baseline best-fit contaminants as truth
(`make_basecont_config.py`; DR1 + hires, square): predicted +0.12 sigma
(flat A +1.37, log A -2.08), consistent with the +0.15 sigma predicted on
the data fit itself.
