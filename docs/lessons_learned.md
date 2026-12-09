# Lessons learned

Short, dated notes on what was tried, what was measured and what was decided,
so that the same questions are not reopened. Newest first.

## 2026-12-09 — The forest_mpg_gp predictive variance is not a calibrated error

`scripts/validation/gp_variance/` (notebook `gp_variance_vs_l1o.py`, the 31 l1O
GPs). In transformed Arinyo space the GP gives one sigma for all 8 outputs
(shared kernel), but their l1O errors differ by 20x: std of error / sigma is
0.12 for `bias` and 0.65-2.5 for the others (q2 2.5). Propagated to P1D
(30 sims x 11 z, the set behind cup1d's l1O covariance), the GP sigma is 7-9%,
flat in k, against an actual l1O error of 1.3-2.3%: 4-5x too large, dominated
by the `bias` step (P1D ~ bias^2). Per-output rescaling leaves it 2-3x too
large, because the parameter errors are correlated and cancel in P1D. The GP
sigma does rank which simulations are hard (Spearman 0.75 in parameters, 0.77
in P1D). Decision: keep the l1O covariance; the GP variance cannot replace it.
A position-dependent rescaling of the l1O covariance by the GP sigma is
possible but not adopted.

## 2026-12-09 — With the DR1 contaminant truth the n_star shift is small

`scripts/validation/hcd_boundary/predict_shift.py` predicts the prior-volume
shift from a best fit alone (Laplace approximation in the amplitudes A, where
the model is linear: Gauss-Newton Hessian, n_star = n_true + beta.(A - A_true),
<A> from sampling the 14 amplitudes under the prior on A >= 0; ~5 min).
Validated on the DR1 + hires null-truth forecast (30000-step chain): flat A
+3.06 vs +3.12 sigma, flat s (square) +2.06 vs +1.72, flat log A +1.32 vs
+0.72 (ESS 46); absolute shifts and widths are ~1.5-2x too large, so it is
semi-quantitative. With the DR1 best-fit metals and HCD as truth it predicts
for square amplitudes +0.76 sigma (DR1) and +0.25 sigma (DR1 + hires); for log
amplitudes -1.4 and -2.1 sigma (the log prior pulls the weak amplitudes to 0,
n_star low: the sign of the real DR1 log chain, median 0.6 sigma below its
best fit); for flat A +2.1 and +1.6. The debug chains (4000 steps, acceptance
0.13, not converged) give +0.2 sigma (DR1) and +0.2-0.3 sigma (DR1 + hires).
The null-truth bias is thus mostly a feature of a truth the data exclude;
square amplitudes are the least biased option for a realistic truth. The
+0.25 sigma is partly a cancellation and depends on the true amplitudes
(scaling them x0.5 / x1 / x2: DR1 + hires +0.81 / +0.24 / -0.01 sigma, DR1
+1.28 / +0.78 / +0.19; flat A +2.2 / +1.5 / +1.0). Per amplitude (DR1 + hires,
x1): amplitudes at zero push n_star up (sub-DLA z = 2.2 +0.20, small DLA
+0.11 / +0.13, sub-DLA z = 4.2 +0.05), amplitudes measured at 0.3-1 sigma pull
it down through the A^-1/2 weight of square amplitudes (LLS -0.06 / -0.04,
large DLA -0.08 / -0.04, SiIIa-SiIIb -0.05). Metals contribute < 0.05 sigma in
total (f_Lya_SiIII is measured at 11 sigma; its large beta per unit A is
irrelevant). On the real DR1 + hires baseline fit (blinded,
`$SCRATCH/baseline_20261208`, square amplitudes) the predicted shift of the
n_star marginal from the best fit is +0.15 sigma (flat A +1.27, log A -1.69);
the amplitudes at zero (sub-DLA z = 2.2 +0.31, large DLA z = 4.2 +0.22) are
offset by those measured at 0.4-1 sigma (small DLA -0.10 / -0.23, LLS, SiIIa-
SiIIb). The baseline debug chain (4000 steps, not converged) has the marginal
0.2-0.3 sigma below the best fit: both at the <= 0.3 sigma level. Square
amplitudes keep the prior-volume effect on n_star small for these data.
A noiseless forecast with these best-fit contaminants as truth gives the same
prediction (+0.12 sigma square, +1.37 flat A, -2.08 log A).
The tool can be run on every data fit to flag projection effects.

## 2026-12-09 — All four HCD classes are needed; real data show no second minimum

Dropping the sub-DLA and DLA terms (only LLS, HCD_damp1, free) is not an
option. Noiseless DR1 forecast whose metal and HCD truth is the DR1 best fit
(`data/ics/DESIY1_QMLE3_lace_mpg_ic_global.npy`, matching Table D2 of
arXiv:2601.21432): the full model recovers the truth (chi2 0, n_star exact),
the LLS-only model ends at chi2 37 (30 with the extended hull) and shifts
n_star by -0.048 (+0.039 with the extended hull), i.e. ~2-3 sigma, with a sign
set by details. The data can tell the classes apart at ~5-6 sigma combined,
as in the DR1 paper (strong n_star shift when LLS and sub-DLAs are dropped).
Configs: `scripts/validation/hcd_boundary/make_dr1cont_configs.py`.
The n_star bias of null-truth tests is therefore measured next with the DR1
contaminant truth (full model), the case that matters for the data.
Minimizer multimodality (2026-12-08 entry) on real data: in the 20500-step
DR1 and DR1 + hires chains (log amplitudes, cup1d 51330ce) no sample beats the
minimizer start (Delta(-2 lnP) <= 0.02, same n_star), so no sign of a second,
better minimum there; the noiseless-mock minima are shallow (chi2 differences
of ~1-2), plausibly along the same flat HCD-n_star directions (not checked).
Literature (2026-12-09 reading of arXiv:2607.02498, 2507.20991, 2412.03503,
2405.00261): Jeffreys priors, non-flat volume measures and nuisance
orthogonalization reduce projection effects for unbounded nuisances; none
treats a parameter whose truth is at a physical bound (2507.20991 excludes it
explicitly). Only ITEM priors (2405.00261) choose bounded uniform priors, by
bias/coverage tests on mocks. For an amplitude entering linearly the Jeffreys
prior is flat in A, the worst of our options (+3.1 sigma in null tests).

## 2026-12-09 — n_star is biased high by the HCD amplitude boundary

Every 30000-step chain (noiseless forecasts DR1 and DR1 + hires, mpg_central,
mpg_seed and nyx_central mocks, all with null contaminants as truth) ends with
n_star 1.4-1.8 sigma above the truth; the debug chains (4500 steps) had not
moved there yet. Regressing n_star on the 14 square amplitudes A = s^2 over
the second half of each chain: the 8 HCD amplitudes shift n_star by +1.7 to
+2.0 sigma (each 0.2-0.4 sigma), the 6 metal amplitudes by < 0.1 sigma, and
the prediction at A = 0 is within 0.4 sigma of the truth. Cause: the truth
puts the HCD amplitudes at the prior edge A >= 0, so their marginal posteriors
sit at A > 0, and each is positively correlated with n_star (HCD adds
large-scale power, compensated by a bluer slope). A projection effect, not a
failure of the fit: the highest-lnP sample of the DR1 + hires forecast is at
n_star -2.284 (truth -2.297). The data are concerned too: in the DR1 + hires
baseline fit only HCD_damp1 is detected (s = 0.45 +- 0.11); the other HCD
amplitudes are within 1-2 sigma of zero (HCD_damp2_0 and HCD_damp4_1 at
s ~ 0.01). `scripts/validation/hcd_boundary/`.
The size of the shift is set by the prior on A (importance reweighting of the
DR1 + hires forecast): flat in A +3.1 sigma, flat in s (A = s^2, current)
+1.7 sigma, flat in log A (DR1 paper) about +0.7 sigma or less. A
reparametrization with a flat prior is a choice of prior and only moves the
shift; the log prior hides it in null mocks by favouring A ~ 0, which pulls
weakly detected amplitudes of the data to zero.

## 2026-12-09 — ACCEL2 mocks were built on the snapshot redshifts

`data_accel2.Accel2_P1D` had its two loaders' names swapped: `interp_to_cov=True`
(set by the factory) kept the 6 native snapshots instead of interpolating the
P1D in z to the data redshifts, so the DR1 + hires accel2 mock had 4 redshifts
(2.6, 3.0, 3.6, 4.0) instead of 11. Its IGM truth, cosmic-variance covariance,
minimizer fit and chains up to 2026-12-08 are invalid (kept as `*.4z_invalid`
on $SCRATCH); the broad, drifting accel2 posterior came from this. Checked:
mpg_central, mpg_seed, nyx_central and nyx_seed mocks have the 11 data
redshifts and the data k bins (mpg drops the lowest-k DESI bin per z, which is
below the box k_min: 678 vs 681 points).

## 2026-12-08 — The minimizer stops in different minima on noiseless mocks

On noiseless nyx_central with the cosmic-variance covariance, minimizer starts
at the fiducial point and at the truth end in minima about 1 sigma apart in
n_star, and the lowest chi2 is not always the one from the truth (DR1: chi2
2.26 at n_star -1.23 sigma from the fiducial start, 4.55 at -0.14 sigma from the
truth; DR1 + hires: 11.04 at -0.39 sigma vs 9.96 at -0.02 sigma). Decision: mock
(and data) results are quoted from the chains, not from the minimizer; the
minimizer only provides the chain start.

## 2026-12-07 — Quadratic amplitudes adopted for DR1 + hires

HCD and metal amplitudes A = s^2 (`otype: square`): on DR1 + hires
(ForestFlow, minimizer) Delta2_star and n_star move by +0.03 / +0.08 sigma vs
log amplitudes (chi2 791.70 vs 791.48), within the agreed 0.1 sigma, so they
are the DR1 + hires baseline. Noiseless forecasts then have chi2 = 2e-10 at
the truth. `scripts/validation/quadratic_amplitudes/`.

## 2026-12-07 — Emulator derivatives near the centre

Small steps (0.05-0.4 training std) from mpg_central at z = 3, inside the
hull: forest_mpg_gp derivatives change smoothly with the step (<= 2% for its
own input at 0.05 std); lace_mpg's d ln P / d n_p changes by ~45% already at
0.05 std (+0.05 and -0.05 differ by 88%), i.e. the GP wiggles on scales far
below the simulation spacing. Details: `scripts/validation/emulator_derivatives/`.

## 2026-12-07 — Emulator derivatives in the extended hull

`scripts/validation/emulator_derivatives/`: at training points shifted by the
DR1 + hires `hull_extend` (n_p +- 0.08, Delta2_p x (1 +- 0.2)), d ln P / d n_p
and d ln P / d ln Delta2_p keep their k shape (corr >= 0.92) and size (-20% /
+35%) for forest_mpg_gp and lace_mpg: no reversion to the GP mean. The n_p
derivative is the least stable (k-independent offset changes by 30-100%).

## 2026-12-07 — Null contaminants in forecasts

The noiseless forecasts have chi2 = 0.097 at the truth because the fit's
null metal amplitudes (log, -10) differ from the truth's (-20); -20 gives
1e-11. Quadratic HCD amplitudes (A = s^2, exact null at s = 0) do not change
it: the HCD was not the source. Forecast recovery is the same with log or
quadratic HCD (Delta2_star, n_star, mean flux, T0, gamma within 0.02 sigma).

## 2026-12-07 — Cost of analytic marginalization of the HCD amplitudes

- First implementation (`Likelihood._marg_templates`): one observation-model
  call per template (a = 0 plus 8 unit vectors = 9 emulator calls) was about
  4x slower per likelihood evaluation than sampling the amplitudes
  (DR1 + Karacayli2022, `forest_mpg_gp`: 186 s vs 44 s per 1000 evaluations).
- Fix: stack the 9 variants along the batch axis and call the emulator once
  (`_tile_rows`). The emulator cost depends on the cosmology/IGM inputs,
  which are the same in the 9 variants, not on the contaminant amplitudes.
  After the fix: 0.247 s vs 0.230 s per evaluation (+7%), still exact
  (stage 0: |d chi2| < 1e-11).
- Rule: an "extra" evaluation of the observation model that only changes
  linear contaminants must reuse the emulator call; always time it against
  the sampled version before adopting it.
- Caveat: the Gaussian marginalization has no positivity bound. Most HCD
  amplitudes other than `HCD_damp1` have large P(a < 0) under it, so it is a
  different prior from the flat positive one of the sampled runs.

## 2026-12-07 — HCD amplitude parametrization

- Log amplitudes (`otype: exp`, `HCD_damp* = -10` as null) have a prior
  ~1/A, which is not integrable at A = 0: undetected amplitudes wander to
  very negative log values and slow chain convergence.
- Linear amplitudes (`otype: const`) with flat priors `[0, max]` behave
  well and reach chi2 792.46 (log baseline 792.48), but put a hard wall at 0.
- Candidate under discussion: A = s^2 with s >= 0 (flat in s, i.e. prior
  ~A^(-1/2) on A: integrable, positive, nearly linear away from 0).

## Chains with square amplitudes: initialization and burn-in (2026-12-08)

- At the null s = 0 of `otype: square` amplitudes the Gauss-Newton curvature
  vanishes (dP/ds = 2 s template), so walkers drawn from the Gauss-Newton
  covariance start over the whole prior of those amplitudes: forecast chains
  started at median ln P -4500 and needed ~15000 steps to relax.
  `mcmc.init_max_sigma` (0.05, cube) and `mcmc.init_region_prob` (0.68:
  walkers inside 2 Delta ln P < chi2_ndim quantile) fix the start.
- The adaptive burn-in must take its reference from the end of the chain: a
  transient covering most of the chain inflates an all-chunk scatter (cut at
  5250 instead of ~15000). Check `lnprob_full.png`.
- Forecast chains with the corrected burn-in: n_star +1.0 sigma (DR1), +1.5
  sigma (DR1+hires), steps/tau ~ 9: not converged, rerun with the new start.
- Nyx cosmic variance (Gaussian, 1000 realizations through the mock
  pipeline): sigma_CV / sigma_DR1 up to 1.2-1.6 at k = 0.0013 s/km, z <= 3;
  median 0.09. The smoothed seed - central difference is ~1.5x the prediction
  in the leading eigenmodes (problems.md #16).
