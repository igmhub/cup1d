# Setup time before the minimizer / sampler (2026-12-16)

`profile_setup.py` times imports, `Args.from_yaml`, `Analysis(args)` (data, emulator, theory,
likelihood) and the JAX compilation of the batch posterior and residual Jacobian, with a cProfile
(`$SCRATCH/setup_profile/<run>/setup.prof`). Login-node CPU, `JAX_PLATFORMS=cpu`.

| | forecast DR1+hires dr1cont | mpg_central mock |
|---|---|---|
| before (NumPy for the forecast) | 18.7 s | 49.6 s |
| after, first run (JAX compiles) | 30.1 s (now on JAX) | 32.6 s |
| after, compilation cache warm | 21.6 s | 24.5 s |

The 5-7 min of the old Slurm logs were LaCE building the MPG archive from JSON (cached since
2026-12-11) and, for Nyx mocks, reading the 3.2 GB Nyx HDF5 (81 s; now a cache, 4.4 s).

What was trimmed (every change checked bit for bit: `dump_covariances.py` against the previous
commit, relative differences < 1e-15, same chi2):

- mock covariance from the reference layout: an O(N^2) Python double loop with ~1M `argmin`/
  `argwhere` calls (`data_gadget`, `data_nyx`, `data_accel2`) -> `base_p1d_mock.reference_covariance`
  (9 s -> 0.1 s);
- `Likelihood.set_icov`: the per-element inflation of the full covariance -> outer products (6.5 s -> 0.1 s);
- LaCE `get_testing_data` averaged the whole archive to keep one simulation -> averages only that one;
- JAX persistent compilation cache (`cup1d.numerics.backend.enable_compilation_cache`,
  `$SCRATCH/cup1d_jax_cache`, override `CUP1D_JAX_CACHE`): XLA compilation 6.7 s -> 0.5 s on a rerun.

Left: imports 4 s, two CAMB runs of the fiducial cosmology 4 s, JAX tracing ~6 s.

JAX for forecasts and fiducial-cosmology variations: `validate_jax_baseline` now accepts
`forecast_<label>` data and any fiducial cosmology (the compiled model rescales
`theory.fid_cosmo` in As, ns as NumPy does). `jax_vs_numpy.py`: chi2 JAX = NumPy within 1e-11 at
random points for the forecasts (plain, cosmic variance x1, emulator x2, LLS), `cosmo.yaml`,
`cosmo_mnu_varh.yaml` and the baseline; Delta2_star, n_star within 2e-16.

## Synthetic data checks (2026-12-16)

- `emu_scale_check.py config [lya|spline] [noise]`: P1D scaling the emulator covariance and chi2.
- `synthetic_cov_spline_check.py config [seeds]`: covariance ratio per z (`mock_cov_scaling`), same kept data in
  both `emu_cov_p1d` modes, spline against the noiseless P1D (uncut grid and kept scales). Log of the DR1+hires
  forecast, mpg_central and nyx_central: `$SCRATCH/setup_profile/synthetic_cov_spline_check.log`; numbers in
  `docs/lessons_learned.md`.
- `lowk_tail_check.py`: mpg_central mock bins below the box fundamental, power-law tail against a quadratic
  extrapolation and the forecast at the truth (log `$SCRATCH/setup_profile/lowk_tail_check.log`).

