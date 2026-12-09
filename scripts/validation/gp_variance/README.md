# GP predictive variance vs leave-one-out error (`forest_mpg_gp`)

Question (`docs/remaining_tests.md`): can the GP predictive variance replace the
leave-one-out (l1O) emulator covariance that cup1d adds to the likelihood
(`ForestFlow/data/covariance/l1O_cov_forest_mpg_gp.npy`, the same at every
point), as a position-dependent emulator error? First step: is it calibrated?

Notebook `gp_variance_vs_l1o.py` (Jupytext; run with
`jupyter nbconvert --to notebook --execute gp_variance_vs_l1o.ipynb`, env `lace`,
~5 min on a login node). It uses the 31 l1O GPs in ForestFlow
`data/gp_emulators/l1O_<sim>.pkl` (alpha 1e-4, Matern 5/2 with fitted
amplitude, as `forest_mpg_gp`). The propagated P1D sigmas are cached in
`$SCRATCH/gp_variance/p1d_gp_sigma.npz` (delete to recompute).

## Results (2026-12-09)

**1. Arinyo parameters** (1661 held-out snapshots, standardized transformed
units). The GP has one shared kernel, so it predicts the same sigma for the 8
outputs; their actual errors differ by a factor 20:

| output | rms error | std of error / GP sigma |
|---|---|---|
| bias | 0.024 | 0.12 |
| bias_eta | 0.101 | 0.65 |
| q1 | 0.129 | 1.26 |
| q2 | 0.272 | 2.52 |
| kvav | 0.086 | 0.84 |
| av | 0.123 | 1.41 |
| bv | 0.074 | 0.96 |
| kp | 0.125 | 1.29 |

GP sigma median 0.063 (5-95%: 0.025-0.20); the nugget (0.01) is negligible.
Across simulations the GP sigma does rank the difficulty: Spearman 0.75 between
the rms GP sigma and the rms actual error of each held-out simulation. Both grow
towards the edges of the hypercube. Some simulations are badly underestimated
(mpg_1: error 0.38 for sigma 0.22; mpg_10: 0.14 for 0.04).

**2. P1D** (30 hypercube simulations x 11 z, val_scaling = 1, k < 6 /Mpc, the
set behind cup1d's l1O covariance; the recomputed l1O residuals match the stored
file to 5e-6). GP sigma propagated with one 1-sigma step per output, in
quadrature:

| k [1/Mpc] | GP sigma (median) | l1O std (cup1d) | std of l1O error / GP sigma |
|---|---|---|---|
| 0-1 | 0.071 | 0.013 | 0.15 |
| 1-3 | 0.071 | 0.016 | 0.18 |
| 3-6 | 0.087 | 0.023 | 0.22 |

The GP overestimates the P1D error 4-5x, nearly flat in k. Ranking per
simulation is still informative (Spearman 0.77).

**3. Why.** A 1-sigma step in `bias` changes P1D by 14.5% (P1D scales as
bias^2), the other outputs by 0.6-4%; and the GP sigma of `bias` is 8x too large.
Rescaling each output's sigma by its measured std (in-sample) reduces the
overestimate to 2-3x (std 0.25-0.35); the rest is because the parameter errors
are correlated and largely cancel in P1D, which a shared-kernel GP with
independent outputs cannot know.

## Conclusion

The GP predictive variance is **not calibrated** as an absolute error, neither
per Arinyo parameter nor in P1D, so it cannot replace the l1O covariance (step 2
of the plan is not reached). What it does carry is the relative difficulty
across parameter space (rank correlation 0.75-0.82). A possible use, not
adopted: rescale the l1O covariance by a position-dependent factor from the GP
sigma, `C_emu(x) = C_l1O * (sigma_GP(x) / sigma_ref)^2`, with `include_logdet`
on (`remaining_tests.md`, caveat 3).
