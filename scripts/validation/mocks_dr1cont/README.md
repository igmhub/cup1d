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
