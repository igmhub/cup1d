# arinyo_direct: P1D fit with the Arinyo model directly (no emulator)

Plan: `docs/plan_arinyo_direct_fit.md` (phases 1-4). Model: `emulator_label: arinyo_direct`
(`cup1d/emulator/arinyo_direct.py`, histories `cup1d/models/arinyo.py`, defaults section `fid_arinyo`
of `configs/cm2026/cm2026_defaults.yaml`). Configs `configs/hires/variations/arinyo_direct.yaml`
(DR1 + hires) and `DESI_only_arinyo_direct.yaml` (DR1).

Current setup (2026-12-18, second stage): the 8 Arinyo coefficients are free functions of z, each a linear
interpolation between 4 geometric nodes (ln|c| for b_delta, b_eta, kvav, av, bv, kp; q1, q2 linear). No IGM
parameters, no hull, no emulator covariance. Very wide flat priors on the nodes and on As, ns. Mean flux of the metal
model fixed to the Turner+24 fit (`label_mF: Turner24`: chi2 0.80 for 22 points). The first stage (results below:
power-law biases, two nodes, priors 2x the training range, forest_mpg emulator covariance) is kept for the record.

## Scripts

| script | what |
|---|---|
| `training_arinyo_table.py` | Arinyo fits of the training simulations -> `data/arinyo/training_arinyo.json` (per-z quantiles, power-law ranges) |
| `synthetic_validation.py` | Phase 3: noiseless forecasts `exact` (data = direct model at the mpg_central fits) and `emulator` (data = forest_mpg_gp at the DR1 best fit); minimizer, exact JAX Hessian |
| `second_start.py` | Phase 4: second minimizer start on data, from the forest_mpg best fit projected onto the histories |
| `compare_data.py` | Phase 4: direct vs forest_mpg on data (blinded star plane, Arinyo histories, z = 2.33 values) |
| `node_scan.py` | One minimizer per node set (biases / q1-bv / kp), started at a previous best fit, exact Hessian |
| `node_scan_greedy.py` | Greedy node scan (AIC) over the three groups with `node_scan.py` |

Derived Arinyo coefficients of any chain (phase 1): `derived.npz` now stores them at the data redshifts and at
z_ref = 2.33 (`*_ref`), with `beta = b_eta f / b_delta`. Old chains: `cup1d.inference.derived.recompute_derived(folder)`
(checks that Delta2_star, n_star are reproduced). Figure: `PosteriorPlotter.arinyo_histories(split=None)`.

Outputs: `$SCRATCH/arinyo_direct/{validation,phase4,compare}/`; minimizers in
`$SCRATCH/out_DESI_DR1/DESIY1_QMLE3__Karacayli2022/arinyo_direct/arinyo_direct/chain_1` and
`$SCRATCH/out_DESI_DR1/DESIY1_QMLE3/DESI_only_arinyo_direct/arinyo_direct/chain_1`.

## Results (2026-12-18)

### Phase 3: synthetic data (noiseless, real covariance; 46 free parameters)

| test | n data | chi2 truth | chi2 start | chi2 fit | dDelta2_star (sigma) | dn_star (sigma) | sigma(Delta2_star) | sigma(n_star) |
|---|---|---|---|---|---|---|---|---|
| exact, DR1 + hires | 802 | 4e-26 | 257.7 | 0.000 | +0.004 (+0.04) | 0.000 (0.00) | 0.096 | 0.053 |
| exact, DR1 | 681 | 4e-26 | 221.1 | 0.000 | -0.008 (-0.08) | 0.000 (0.00) | 0.093 | 0.052 |
| emulator, DR1 + hires | 802 | - | 2850.9 | 19.41 | +0.440 (+2.80) | +0.136 (+2.40) | 0.157 | 0.057 |
| emulator, DR1 | 681 | - | 1137.5 | 12.70 | -0.088 (-1.32) | +0.136 (+2.44) | 0.067 | 0.056 |

The exact test passes. The emulator test fails: the two-node / power-law histories cannot follow the GP's
histories (chi2 305 at their best in-family projection), the valley is flat and has several minima (from the
projection the fit reaches chi2 18.8 with dDelta2_star +0.08 sigma, dn_star +1.75 sigma), and the mismatch
goes into n_star. sigma(Delta2_star) is ~3x that of forest_mpg (b_delta^2 - As degeneracy).

### Phase 4: data (minimizers, exact Hessian)

Shifts relative to the forest_mpg chain_3 median (blinded-safe differences), in units of that chain's sd.

| data | fit | free | chi2 | dDelta2_star | dn_star | at z = 2.33: b_delta, beta |
|---|---|---|---|---|---|---|
| DR1 + hires | forest_mpg best fit | 48 | 786.27 | -0.051 (-0.97) | +0.013 (+0.51) | -0.119, 1.63 |
| DR1 + hires | arinyo_direct | 46 | 797.00 | +0.049 (+0.93) | +0.046 (+1.77) | -0.072, 3.60 |
| DR1 + hires | arinyo_direct, 2nd start | 46 | 797.00 | same point | | |
| DR1 | forest_mpg best fit | 48 | 668.31 | -0.061 (-0.80) | +0.007 (+0.16) | -0.125, 1.54 |
| DR1 | arinyo_direct | 46 | 683.56 | -0.121 (-1.58) | +0.113 (+2.50) | -0.072, 2.89 |
| DR1 | arinyo_direct, 2nd start | 46 | 688.24 | +0.105 (+1.37) | -0.064 (-1.43) | -0.069, 3.95 |

Lya BAO (holography paper Table 2): b_delta sigma8/sigma8_fid = -0.132 +- 0.006, beta = 1.55 +- 0.09 (DR1).
The direct fits leave the training range and sit on prior bounds; DR1 has two minima. Details: `docs/lessons_learned.md`
(2026-12-18, arinyo_direct) and the report `docs/reports/2026-12-18_arinyo_direct.html`. Smoke tests of the sampler
(`--test`, JAX) pass for both configurations; no chain has been run.

### Node scans (second stage; minimizers only)

DR1+hires, wide As/ns priors (`$SCRATCH/arinyo_direct/nodes_wide/`): chi2 4/4/4 780.71, 5/4/4 773.58, 4/5/4 772.85,
5/5/4 769.24 (biases / q1-bv / kp). forest_mpg at its best fit: 786.27 with its emulator covariance, 2021.5 without.
First greedy scan with emulator-training As/ns priors in `$SCRATCH/arinyo_direct/nodes/`; DR1 4/4/4 from the training
medians in `nodes_altstart/`. Tables, shifts and histories: lessons_learned 2026-12-18 and the report.
