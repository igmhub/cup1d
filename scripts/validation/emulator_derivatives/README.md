# Robustness of the emulator derivatives

Question: are d ln P1D / d(emulator input) stable across parameter space, and
in particular in the region that `hull_extend: {n_p: 0.08, Delta2_p: 0.2}`
(DR1 + hires configs) adds to the training hull? A GP with a stationary
kernel reverts to its mean far from the training points, so its derivatives
would shrink there and the emulator would stop responding to the parameters.

`derivatives.py` (login node, a few minutes; `--mode all` adds tests 2-3):

```bash
python scripts/validation/emulator_derivatives/derivatives.py --out $SCRATCH/emulator_derivatives
```

Delta2_p and n_p are always set through the cosmology: As and ns come from
the target Delta2_p and n_p at z = 3 with LaCE's closed-form inverse of the
primordial rescaling (`RescaledCosmology.primordial_for_linP_Mpc_params`;
valid because the background is fixed), and the emulator inputs and the linear
power ForestFlow projects are recomputed from that cosmology; mF, sigT_Mpc,
gamma and kF_Mpc are set directly. Derivatives by central differences, d ln P / d ln Delta2_p for the
amplitude, k = 0.1-4 1/Mpc.

Three tests:

0. **Local test (default)**: start at the centre (the mpg_central inputs at
   z = 3, inside the hull) and move one input at a time by +-0.05, 0.1, 0.2,
   0.4 x its training standard deviation (all steps inside the hull); at
   every point recompute all six derivatives and compare with the centre.
1. **Lines through the training centre** along each input (figure
   `derivatives.png`). Hard to read: a line along one input leaves the
   training cloud almost at once (the inputs are correlated through z, e.g.
   high Delta2_p goes with high mF), and the two emulators disagree already
   inside the per-input training range. Kept for reference only.
2. **Hull-extension test** (the relevant one): 30 random training points,
   n_p shifted by up to +-0.08 and Delta2_p scaled by up to 1 +- 0.2, one at
   a time (shifts in units of `hull_extend`); derivative at the shifted point
   vs at the training point itself.

## Results (2026-12-07)

### Local test

Finite differences are converged (step 0.01 std; 0.0025-0.02 std agree to
< 0.2%). Change of derivative i when input j moves (mean_k |d - d0| /
mean_k |d0|), at +0.05 / +0.4 std:

- **forest_mpg_gp: smooth.** The change grows with the step: at 0.05 std
  <= 8% (mostly <= 2%), at 0.4 std up to 20-55% (largest: d/d n_p and d/d kF
  when mF or kF move, i.e. physical couplings). Its own-input changes are
  0.2-2% at 0.05 std.
- **lace_mpg: rough in n_p (and Delta2_p, kF).** Moving n_p by only +-0.05 std
  (~0.0013) changes d ln P / d n_p by 42-46%, and d(+0.05) - d(-0.05) is 88%
  of it; at 0.4 std the change is no larger (26%). The same for Delta2_p
  (14%), kF (8-11%), gamma (5-10%). The GP is smooth on scales << 0.05 std
  (the finite differences converge) but wiggles on scales well below the
  spacing of the training simulations: short GP length scales, likely in n_p
  (30 simulations, all snapshots of one simulation share n_p).
- Consequence: the lace_mpg n_p response (hence n_star) has small-scale
  structure the simulations do not support; ForestFlow's does not.
  Logged in `docs/problems.md`.

### Hull-extension test

Median over the 30 points; shift -1 / -0.5 / 0 / +0.5 / +1 x hull_extend.

| emulator | derivative | size, \|d\| / \|d0\| | shape, corr(d, d0) | mean \|d - d0\| / \|d0\| |
|---|---|---|---|---|
| forest_mpg_gp | d/d n_p | 1.34 1.18 1 0.90 1.04 | 1.00 1.00 1 1.00 0.97 | 0.60 0.33 0 0.40 0.87 |
| forest_mpg_gp | d/d ln Delta2_p | 1.24 1.10 1 1.02 1.08 | 0.98 1.00 1 1.00 0.99 | 0.24 0.11 0 0.10 0.18 |
| lace_mpg | d/d n_p | 0.97 1.08 1 0.81 0.94 | 0.95 0.99 1 0.98 0.92 | 0.95 0.62 0 0.67 1.11 |
| lace_mpg | d/d ln Delta2_p | 0.84 0.99 1 0.98 0.93 | 1.00 1.00 1 1.00 0.99 | 0.20 0.16 0 0.17 0.26 |

- No collapse: in the extended region the derivatives keep their k shape
  (correlation >= 0.92) and their size within -20% / +35%. The emulators do
  not revert to their mean there, so `hull_extend` (0.08, 0.2) is not ruled
  out by the derivatives.
- The d/d n_p derivative changes by 30-60% (FF) and 60-100% (LaCE) in mean
  absolute difference, mostly a k-independent offset (the shape correlation
  stays ~1): the n_p response is the least stable one, already at half the
  extension (inside the training spread of n_p, +-0.048).
- This does not test accuracy (no simulations there): only that the emulators
  keep responding smoothly.

Idea (not done): if the derivatives are nearly constant, a GP with a linear
mean function (or a linear kernel term) would keep them constant beyond the
training points instead of reverting to the mean. See
`docs/remaining_tests.md`.
