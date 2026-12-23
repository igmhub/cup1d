# cup1d/p1ds

## Modules
- `factory.py` `set_p1d(args, data_label, archive=None, theory=None)`: dispatch on `data_label`:
  - `DESIY1_*` -> `observations/data_DESIY1.P1D_DESIY1` (`set_p1d_filename`: suffix `QMLE3` | `QMLE` | `FFT_dir` | `FFT3_dir` -> FITS under `data/p1d_measurements/Karacayli2025` or `Ravoux2025`).
  - `Karacayli2022`, `Karacayli2024`, `Walther2018`, `Chabanier2019`, `Ravoux2023` -> `observations/data_<label>.P1D_<label>`. (`data_PD2013.py`, `data_Irsic2017.py` exist but are not dispatched.)
  - `mpg*` -> `synthetic/data_gadget.Gadget_P1D` (Cabayol23 MPG archive), `nyx*`/`sherwood` -> `synthetic/data_nyx.Nyx_P1D`, `accel2` -> `synthetic/data_accel2.Accel2_P1D` (both from the LaCE Nyx archive `NYX_MOCK_VERSION`; archives cached in `_MOCK_ARCHIVES`), `priya_0|1|2` -> `synthetic/data_priya.Priya_P1D` (high-resolution PRIYA P1D in `data/priya`, z = 2.2-4.6; bins beyond its k and z range are dropped, not extrapolated; `gamma` and `kF_Mpc` are NaN; truth cosmology `true_cosmo_label: priya_<i>`), `forecast_<layout>` -> `synthetic/forecast.Forecast_P1D`. All synthetic labels need the "true" `theory`.
  - Simulation mock labels are `<sim>` (reference = `synth_cov_label`) or `<sim>@<reference>` (`split_mock_label`), e.g. `[mpg_central@DESIY1_QMLE3, mpg_central@Karacayli2022]` for DR1 + hires. Mocks and forecasts copy grids, bin edges and covariance of the reference as read by `set_p1d(args, reference)` (reader scale cuts) when it is in `SCALE_CUT_READERS`; `synthetic/base_p1d_mock.reference_layout` / `reference_bin_edges`.
  - Forecasts with `k_rebin_factor > 1` average the true theory over the reference bins with `cup1d.utils.rebinning.Rebinning` (one data set per grid), so the noiseless forecast is the likelihood model at the truth (chi2 = 0 for one data set).
  - `is_synthetic_data_label`, `split_mock_label`, `resolved_scale_cuts`, `scale_cut_options`, `SCALE_CUT_READERS`, `READER_SCALE_CUTS`.
- `base_p1d_data.py` `BaseDataP1D`: container + `_drop_zbins` (z selection, inclusive) + `validate_p1d_contract`. Attributes: `z`, `k_ikms`, `P1D_kms`, `cov_P1D_kms`, `cov_stat_P1D_kms`, `P1Dsmooth_kms`, `k_ikms_min`/`k_ikms_max` (bin edges), and the concatenated `full_zs`, `full_k_ikms`, `full_P1D_kms`, `full_cov_P1D_kms`, `full_cov_stat_P1D_kms`; `blinding` / `apply_blinding`. `get_P1D_iz`, `get_cov_iz`, `plot_p1d`.
- `synthetic/single_fluid_ic.py`: `single_fluid_ic_ratio(k_ikms, z, form)` = P1D(single-fluid IC) / P1D(two-fluid IC) (Nyx and ACCEL2 vs MPG): `nyx_team` (default) = 1 / `ref_nyx_ic_correction` (C is two-fluid / single-fluid at fixed IGM: mock x C), `native_plateau` / `native_logistic` (ratio at each run's own mean flux, below 1; only with a two-fluid mean flux, `single_fluid_mean_flux_ratio`); measured on nyx_3 / nyx_3_ic (`scripts/validation/nyx_ic_correction/`). With `mock_ic_correction: <form>` `set_p1d` passes `single_fluid_ic=<form>` to Nyx and ACCEL2 mocks (`has_single_fluid_ic`), and `BaseMockP1D.observed_binned` divides the simulation P1D by the ratio on the fine grid, before the observation model.
- `synthetic/base_p1d_mock.py` `BaseMockP1D`: optional Gaussian noise (`add_noise`, `seed_noise` -> `get_Pk_iz_perturbed`), `set_truth(theory, zs)` stores true cosmology/IGM for the fitter.
- `smooth_p1d.py`: smooth P1D used to scale the relative emulator covariance (penalized spline in (ln k, ln P), GCV x `lam_factor`). Cached as `<measurement>.smooth_p1d.npz` next to the FITS/text file, keyed by a hash of inputs and settings (`smooth_measurement`, `smooth_per_redshift`, `read_cache`, `cache_path`, `SMOOTH_DEFAULTS`).

## Units and layout
- Velocity units throughout: `k_ikms` [s/km], `P1D_kms` [km/s], covariance [(km/s)^2]. Lists are per redshift and ragged (each z has its own k grid).
- `full_*` arrays are the concatenation of the per-z blocks in redshift order; the likelihood and `ExternalP1DLikelihood` rely on this order (the external class checks it).
- `cov_P1D_kms - cov_stat_P1D_kms` is treated as the systematic part (scaled by `cov_factor.val_syst`).

## Scale cuts
- Top-level YAML `kmin_ikms`, `kmax_ikms`, `kmax_nyquist_fraction` override the per-reader `reader_scale_cuts` entry, only for readers listed in `SCALE_CUT_READERS` (prefix match on the label). Others keep their own range.
- DESI DR1: `kmin_ikms` 1e-3, Nyquist fraction 0.5 of `pi / dv(z)` with 0.8 A pixels (`cup1d.constants.DESI_PIXEL_WIDTH_A`), and bins with diagonal covariance >= `max_cov` (1e3) dropped (unmeasured). Smooth P1D is fitted BEFORE the cuts (no border effects).
- `READER_SCALE_CUTS` and `smooth_p1d.SMOOTH_DEFAULTS` are fallbacks that duplicate the YAML defaults (`reader_scale_cuts`, `smooth_p1d`): change them together.

## Pitfalls
- Blinding: DESI DR1 reads the `BLINDING` FITS header (or `EXTNAME == "P1D_BLIND"`); `Likelihood` builds its offsets from the first blinded data set. Do not change seeds/blinding handling incidentally.
- `data_bias` (DESI) multiplies the P1D and the statistical covariance by `data_bias^2`.
- `cov_fname="default"` (YAML `p1d_cov_fname`) pairs a variant measurement with the baseline covariance of `data_label`.
- Readers that do not pass `cov_stat` (e.g. `Karacayli2024`, `Chabanier2019`, `Ravoux2023`) end with `cov_stat_P1D_kms == []`; `Likelihood.set_icov` indexes it per redshift, so check before using them in a native likelihood.
- Multiple data sets (`data_label` list) at the same redshifts share one fine k grid when `shared_k_grid: true` (`cup1d/utils/rebinning.py::shared_fine_grid`); redshift sets must match exactly for that.
- `Forecast_P1D` supports `Chabanier2019`, `Karacayli2022` and `DESIY1*` layouts. Through `set_p1d` the reference has the YAML scale cuts and `cov_syst_type`; mocks/forecasts carry no `P1Dsmooth_kms` (the emulator covariance then scales with the mock P1D). `Args.from_yaml` selects the synthetic defaults by itself when a `data_label` is synthetic (explicit `synthetic=False` still wins).
- Sim truth: `data.truth` holds the true cosmology and the IGM of the `true_igm` labels (`IGM_histories.npy`); the per-snapshot simulation IGM (`mF`, `sigT_Mpc`, `gamma`, `kF_Mpc`, `dkms_diMpc`) is in `data.testing_data`. For `nyx_seed` use `true_cosmo_label: nyx_central` (LaCE's default Nyx catalogue has another `nyx_seed`); `accel2` has no IGM history (zeros in the Nyx `IGM_histories.npy`).
- `smooth_p1d` caches are written next to the data in `data/p1d_measurements`; a changed setting writes a new cache entry (atomic write, `_write_atomic`).
