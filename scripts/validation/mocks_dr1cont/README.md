# Simulation mocks with the DESI DR1 contaminants

The null-contaminant mocks (HCD and metal amplitudes at 0) put the true
amplitudes on the A >= 0 boundary and bias n_star through the prior volume.
The forecasts with the DR1 best-fit contaminants as truth showed no such bias
(`docs/reports`, forecasts page). These are the same simulation mocks with
the same contaminant truth.

## Files

- `make_configs.py`: writes
  `configs/mocks/<sim>/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml`
  for mpg_central, mpg_seed, nyx_central, nyx_seed and accel2: `base_config`
  the null-contaminant mock config, plus `true_cont` = `fid_cont` = DR1 best
  fit (square amplitudes; the truth of the forecasts `*_sq_dr1cont`). The
  minimizer starts the contaminants at the truth (s = 0 is a stationary
  point of A = s^2).
- `prepare_mocks.py`: builds every mock and its null version, prints the
  contamination ratio, checks that the contaminant truth is recorded, compares
  chi2 at the truth, and writes the cosmic-variance covariances of the
  single-box mocks rescaled to the contaminated mock
  (`$SCRATCH/cv_covariance_v3_dr1cont`).
- `run_minimizers.sh`: Slurm array of the five minimizers (outputs
  `$SCRATCH/mocks_dr1cont`).

## How the mock is made

As the likelihood builds its model: the smoothed simulation P1D on 32
points inside each data bin (the loader's interpolator), times the
observation model of the true theory (contaminants with the simulation's own
mean flux, `simulation_mean_flux`; resolution), averaged uniformly over the
bin (`BaseMockP1D.observed_binned`). Null-contaminant mocks are bin averaged
too now (chi2 at the truth on mpg_central 14.3 -> 14.4).

Checks (`prepare_mocks.py`), chi2 at the truth, null -> contaminated:
mpg_central 13.2 -> 15.0, mpg_seed 12.1 -> 13.3; nyx_central 296 -> 312,
nyx_seed 289 -> 308, accel2 290 -> 308 (their recorded IGM truth is
mpg_central's, hence the large values). Contaminated / null P1D: 0.98-1.29
(DR1), 1.00-1.14 (hires).

## Cosmic variance

Unchanged method (`scripts/validation/cosmic_variance/`): the relative
covariance of the box (4000 realizations, IGM truth of `cv_igm_truth_mf`) is
the same; only its absolute version is rescaled to the contaminated mock.
The open caveat stays: a coherent 0.3-0.6% offset between the Nyx seeds is
not in the Gaussian model.

## Results

(to fill after the minimizers)

IGM truth of the single boxes (`igm_truth_chi2.py`, chi2 null / DR1 cont.,
802 points, no cosmic variance): simulation-measured IGM nyx_central inf
(outside the emulator hull: kF at its bound, mF 15% off), nyx_seed 283 / 299,
accel2 1488 / 1585; fitted IGM truth (4 nodes, simulation mean flux) 72 / 75,
38 / 40, 80 / 89. The fitted truth is the reference for IGM recovery.

## Mock table (2026-12-10)

`mock_table.sh <sim> <none|accel2_r50_r25|accel2_r50_r25_samemf> <base|igm>`: baseline (all free) and
IGM-only (cosmology and contaminants at the truth) minimizers, outputs `$SCRATCH/mock_table` (the
uncorrected single-box baselines are in `$SCRATCH/mocks_dr1cont_ictc`). Nyx and ACCEL2 × IC correction C;
Sherwood (SPH, added 2026-12-10, `configs/mocks/sherwood/`) none. Shifts in forecast σ.

| mock | resolution | baseline χ² | Δ²★ | n★ | IGM-only χ² |
|---|---|---|---|---|---|
| mpg_central | — | 1.65 | −0.11 | −0.15 | 2.64 |
| mpg_seed | — | 1.17 | +0.16 | +0.03 | 1.68 |
| sherwood | none | 7.02 | −2.17 | +0.09 | 16.28 |
| sherwood | sherwood_sph | 15.32 | −1.97 | −0.29 | 46.21 |
| nyx_central | sherwood_sph | 7.08 | −2.01 | +0.25 | 57.35 |
| nyx_central | none | 4.64 | −2.02 | +0.48 | 22.88 |
| nyx_central | A | 20.22 | −2.14 | −1.06 | 99.51 |
| nyx_central | B | 10.77 | −1.06 | +0.12 | 106.62 |
| nyx_seed | none | 5.33 | −0.19 | −0.01 | 10.61 |
| nyx_seed | A | 14.36 | −0.07 | −2.42 | 82.13 |
| nyx_seed | B | 7.14 | +2.00 | −0.10 | 92.89 |
| accel2 | none | 7.68 | +0.95 | +0.84 | 17.88 |
| accel2 | A | 9.46 | +2.15 | −1.61 | 83.98 |
| accel2 | B | 10.08 | +2.14 | −1.00 | 102.93 |

Contaminants fixed at the truth, cosmology free: nyx_central −0.21 / −0.49 (χ² 20.48), Sherwood
−1.36 / +0.32 (χ² 7.07). The resolution correction (A, B) raises the IGM-only χ² of every Nyx and
ACCEL2 box to 82–107: rejected. Sherwood misses Δ²★ like nyx_central without any correction.

## Simulations not usable as mocks (2026-12-10)

- **Nyx cosmo_grid_14-17 (nyx_14 ... nyx_17):** no `native_parameters` in the Sept2025 archive, only
  `new_thermal_lhd_0-3`, which are hypercube thermal points drawn independently at each redshift (T0
  jumps between 4600 and 27000 K and the mean flux is non-monotonic between neighbouring snapshots).
  No coherent IGM history in z, so no mock. cosmo_grid_14 is also known to be wrong (skipped by the
  LaCE reader). `get_testing_data` returns nothing for them ("Could not set P1D data"): this is why,
  not a loading bug. Do not add a fallback to another rescaling.
- **nyx_wdm:** warm dark matter, not a CDM test.
- **Seeds:** nyx_0-13 and nyx_3_ic share the seed of nyx_central (mode-by-mode scatter correlated
  0.8-0.97); independent seeds are nyx_central, nyx_seed, nyx_cgan_base, nyx_cgan_val, sherwood, accel2.
