# Cosmic variance of single-box simulation mocks

Nyx (`nyx_central`, `nyx_seed`) and ACCEL2 mocks come from one box each, not
fixed-and-paired like the MPG suite, so their P1D carries the cosmic variance of
the box. Without it in the covariance, the two Nyx seeds (same cosmology and
IGM) give n_star biased by about -2 and +2 to +3 sigma. This folder estimates
that covariance and adds it to the fits.

## Procedure (standard for every single-box mock)

1. **IGM truth** (`igm_truth.py`, notebook `igm_truth_nodes.py`). T0, gamma
   and kF measured in a simulation run with another code need not mean what
   they mean in the MPG training suite of ForestFlow. The truth is therefore
   a fit to the mock with
   - the cosmology fixed to the simulation's,
   - contaminants and systematics fixed at their null values (`n_<name>: 0`),
   - **the mean flux fixed to the simulation's at every data redshift**
     (tau_eff with one node per data redshift, set to the snapshot mean flux,
     log-interpolated for ACCEL2, and held fixed with `mask_pars`),
   - only sigT_kms, gamma and kF_kms free, with 4 nodes each (the DR1
     baseline).

   The fitted thermal state and pressure are the de facto truth; the mean flux
   is the simulation's. (`--fit_mean_flux` frees tau_eff too. Fitting it lets
   the thermal parameters compensate a mean-flux offset, and the truth then
   misses the simulation P1D by 2-8%.) Each fit starts from the lowest-chi2
   fit with fewer nodes, histories matched at the new nodes. The node layouts
   are not nested (3 nodes at z = 2.2, 3.04, 4.2; 4 at 2.2, 2.75, 3.43, 4.2),
   so more nodes can fit worse.
2. **Check that the truth describes the simulation**: `cv_covariance.py`
   prints ForestFlow's P1D at the truth against the raw simulation P1D per
   snapshot.
3. **Covariance** (`cv_covariance.py`, notebook `cv_covariance_checks.py`).
   - The Gaussian variance per line-of-sight box mode and axis is
     sigma^2 = (1/L^2) int d^2k_perp/(2 pi)^2 P3D^2, with ForestFlow's
     Arinyo P3D at the truth. One noise-to-signal curve (mean over the
     snapshots in the data range) is used for all z.
   - It is divided by sqrt(3) for the average over the 3 independent axes of
     the archive (`--n_axes 3`).
   - 1000 realizations (the same fluctuation for every snapshot, which share
     the initial conditions) go through the mock pipeline: replacement or
     average of snapshots, smoothing, interpolation to the data k and z.
   - The covariance of the outputs, times the mock P1D, includes the
     cross-covariance between DR1 and hires of the same simulation.
4. **Fit** with `extra_cov_file: <npz>` (cup1d option). With several data
   sets of one simulation, the likelihood is one joint chi2 over them.
   `refit_with_cv.py --igm_truth` starts the minimizer at the truth (true
   cosmology, null contaminants, IGM of step 1).

```bash
python scripts/validation/cosmic_variance/igm_truth.py configs/mocks/<sim>/DESIY1_QMLE3_forest_mpg_gp.yaml \
    --nodes 4 --path_out $SCRATCH/cv_igm_truth_mf/<sim>
python scripts/validation/cosmic_variance/cv_covariance.py configs/mocks/<sim>/<data>_forest_mpg_gp.yaml \
    --igm_truth $SCRATCH/cv_igm_truth_mf/<sim>/igm_truth.json --igm_nodes 4 --n_axes 3 \
    --n_real 1000 --out $SCRATCH/cv_covariance_v2/<sim>_<data>.npz
python scripts/validation/cosmic_variance/refit_with_cv.py configs/mocks/<sim>/<data>_forest_mpg_gp.yaml \
    --extra_cov $SCRATCH/cv_covariance_v2/<sim>_<data>.npz \
    --igm_truth $SCRATCH/cv_igm_truth_mf/<sim>/igm_truth.json --path_out $SCRATCH/mocks_ff_cv
```

Notebooks are Jupytext `.py` sources: `jupytext --sync <name>.py`, then open
or run the `.ipynb`.

## Results (2026-12-08)

IGM truth, 4 nodes, mean flux fixed (DR1 covariance): chi2 21.30 (nyx_central,
658 dof), 16.91 (nyx_seed), 1.26 (accel2, 237 dof). With the mean flux free:
20.93 and 13.80.

Truth P1D against the simulation P1D (k < 3/Mpc, data redshifts):
- nyx_seed: rms 1-3%.
- accel2: rms 1-2% (4% at z = 2.0).
- nyx_central: rms 2-3%, mostly a coherent +2% offset. A constant offset
  leaves sigma/P1D, and so the covariance, unchanged.

Three axes: the scatter between the axes of one box is 0.96 of the predicted
per-axis sigma, the per-axis seed - central difference is 1.09 x sqrt2 sigma,
and the axes are uncorrelated (pair correlations -0.35, -0.26, +0.04 over 20
modes). The axis average therefore has sigma / sqrt3.

sigma_CV against the DR1 statistical error: up to 1.6 at k = 0.0013 s/km for
z <= 3, falling below 0.3 at k > 0.008 s/km. Compare with the statistical
errors only: the total DR1 errors have single bins with large systematic
errors (z = 2.2, k = 0.0083 s/km: 6.5% against 1.6%).

**Missing component (open).** The Gaussian model treats the box modes as
independent. At k > 1/Mpc, nyx_seed is coherently 0.3-0.6% above nyx_central
at every z and in each of the 3 axes (7-14 sigma for independent modes). After
smoothing, the leading eigenmodes of 2 C_CV give chi2 154 (5 modes) and 187
(10 modes). The two seeds also need a 0.7-1.5% different tau rescaling
(`val_scaling`) at every z to reach the same mean flux. Likely causes, both
box-wide:
- the nonlinear response of small-scale power to the few large-scale modes of
  the box;
- the tau rescaling that compensates them.

A rank-one amplitude term (about 0.4% per box) would cover it; one seed pair
gives only one draw of its size.

Refits with the cosmic-variance covariance (minimizer, forest_mpg_gp; n_star
shift, in brackets without it, smoothed mocks; $SCRATCH/mocks_ff_cv):

| mock | DR1 | DR1+hires |
|---|---|---|
| nyx_central | -1.23 sigma (-2.4) | -0.39 sigma (-1.95); -0.02 sigma from the truth start |
| nyx_seed | +0.69 sigma (+2.32) | +0.68 sigma (+3.19) |
| accel2 | +0.43 sigma (+1.10) | +0.22 sigma (+1.62) |

Delta2_star is within 0.42 sigma in all six. sigma(n_star) grows by 25-45%
for the Nyx mocks. The two Nyx seeds still differ by 1.9 sigma in n_star on
DR1 (1.1 sigma on DR1+hires), consistent with the missing coherent component.
Starting at the truth (`--igm_truth`), the accel2 fits converge in about 3
minutes, against about 15 for a start at the fiducial point.

**Archive check (nyx_seed vs nyx_central, `models_Nyx_Sept2025_include_Nyx_fid_rseed.hdf5`).**
The cosmology attributes are identical, and T0 and gamma agree to 0.05% at
every z, so both runs have the same thermal history. The tau rescaling
needed to reach the same mean flux is 1.5% (z = 2.2) to 0.65% (z = 4.6)
smaller for nyx_seed, falling smoothly with z. So the raw optical depth of
nyx_seed is higher. A Gamma_HI amplitude or UVB-file mistake would give a
roughly constant ratio. A different resolution, starting redshift or IC
generator would also shift the small-scale power coherently, as seen.
Sample variance in a periodic box (no DC mode) can do it only through the
nonlinear response to the box modes. The archive alone cannot tell these
apart: we need the run parameters of both boxes. Known archive errors:
nyx_seed z = 3.8 is a copy of z = 3.6 (problem #13; replaced in the configs),
and nyx_central z = 3.0 has a mean flux 1.3% off the smooth trend (#14).

**Number of realizations (2026-12-08, `cv_convergence.py`, nyx_central
DR1+hires).** The covariance has 2-3 modes: eigenvalues 1, 0.036, 0.002,
then below 1e-4, because one noise-to-signal curve moves every redshift
together. Two runs of 1000 realizations (seeds 0, 1) against one of 4000:

| run | diagonal vs 4000 | leading eigenvalues vs 4000 | Delta chi2 of typical residuals | refit from the truth: Delta2_star, n_star |
|---|---|---|---|---|
| seed 0, 1000 | +4.5% mean | +5.9%, -7.0%, -1.7% | -0.002 of ~800 | +0.52, -0.02 sigma (chi2 9.96) |
| seed 1, 1000 | -3.8% mean | -3.1%, +5.4%, -2.7% | +0.006 of ~800 | +0.63, +0.01 sigma (chi2 9.84) |

1000 realizations give the mode amplitudes to about 5% (sqrt(2/N)). n_star
moves by 0.03 sigma and Delta2_star by 0.11 sigma between independent sets,
far below the missing coherent component (problem #16). Production uses 4000
realizations (`$SCRATCH/cv_covariance_v3`, about 20 min each on a login
node), which halves this.

The minimizer start matters more, in both directions:
- nyx_central DR1+hires: from the fiducial point chi2 11.04 (n_star -0.39
  sigma); from the truth 9.96 (n_star -0.02 sigma).
- nyx_central DR1: from the fiducial point chi2 2.26 (n_star -1.23 sigma);
  from the truth 4.55 (n_star -0.14 sigma).

So the minimizer stops in different shallow minima about 1 sigma apart in
n_star, and the lowest chi2 is not always reached from the truth. With
noiseless mocks a chi2 difference of 1-2 is a real difference between
minima. The chains, not the minimizer, give the mock result.
