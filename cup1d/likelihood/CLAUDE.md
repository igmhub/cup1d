# cup1d/likelihood

## Modules
- `likelihood.py` `Likelihood`: the native likelihood. Owns `Rebin_data` (`cup1d.utils.rebinning.Rebinning`), the effective covariance, free-parameter dicts, Gaussian priors, blinding (`self.blind`), and IC loading.
  - Setup: `__init__` -> `check_emulator_k_range` -> `set_icov` -> `set_free_parameters` -> `theory.set_blob_names` -> `set_Gauss_priors` -> `set_truth` -> `set_model` -> `Blinding.from_data` -> `set_ic_global` / `set_ic_from_z_at_time`.
  - Forward model: `predict_batch(columns)` (the single forward model; one point = batch of one) -> `_emulator_inputs_per_dataset` (inputs on the union of data redshifts) -> `_admissible_rows` (inputs, star priors, hull before emulating) -> `_emulator_p1d_per_dataset` (one emulator call on `_union_emulator_grid`) -> `theory.get_p1d_kms` per rebin group -> `_dataset_fine_p1d` (per-dataset resolution) -> `Rebin_data.rebinning`.
  - Scoring: `log_like_rows` -> `_chi2_rows` (inverse or Cholesky); `get_log_like`, `get_chi2`, `get_log_prior`, `compute_log_prob`, `log_prob`, `log_prob_and_blobs`, `log_prob_and_blobs_batch`; `regulate_log_like` floors at `min_log_like`.
  - Public scalar helpers `get_P1D_kms` / `get_p1d_kms` wrap `predict_batch` (return `None` for a rejected point). `plot_p1d` delegates to `cup1d.postprocessing`.
  - Module functions: `emulator_covariance_path` (`<LaCE data>/covariance/l1O_cov_<label>.npy` or ForestFlow `data/covariance`), `emulator_interpolation_weights`, `evaluation_grids`.
- `parameters.py` `set_free_likelihood_parameters(args, emulator_label)`: ordered free names = `As, ns` (+`nrun` only for Nyx emulators with `vary_alphas`; none with `fix_cosmo`) + `<family>_<node>` for IGM, contaminants, systematics.
- `parameter.py`: plain-dict parameter definitions (`make_parameter`) and unit-cube maps (`values_to_cube`, `values_from_cube`, `values_from_cube_batch`, `value_in_cube`, `value_from_cube`, `error_from_cube`, `values_from_point`, `near_prior_bounds`).
- `external.py` `ExternalP1DLikelihood`: same data/covariance/observation model for raw P1D supplied by an external theory (lya_interface Cobaya); `LikelihoodResult`, `gaussian_residual`. Docs: `docs/external_p1d.rst`.
- `marginal.py`: literature Gaussian chi2 in (`neff`, `DL2`) for comparisons (`gaussian_chi2_McDonald2005`, `..._DESI_DR1`, ...).

## Covariance (`set_icov`, computed ONCE at construction)
- Per redshift: `cov_stat * val_stat^2 + (cov_P1D - cov_stat) * val_syst^2 + emu`, then `* val_full^2`. `cov_factor` entries are picked by nearest `cov_factor["z"]` (`argmin`).
- Emulator term: relative leave-one-out covariance (`zz_zk`, `k_iMpc_zk`, `cov_zk`) interpolated to the data k (converted with the FIDUCIAL `dkms_diMpc`), times `outer(P1Dsmooth, P1Dsmooth)` (falls back to `P1D_kms` if a reader has no smooth P1D) and `val_emu^2`. Frozen: it does not follow the sampled cosmology, which is why dropping log det C is safe (`include_logdet: false` default).
- `emu_cov_terms` (YAML list; null: leave-one-out alone): the relative covariance is the sum of the named terms of `error_terms_<label>.npz` (`emulator_error_covariance`; definitions in `forestflow.emulator.error_terms`). Do not combine it with an `extra_cov_file` holding the Arinyo misfit: it would count twice.
- `emu_cov_type`: `diagonal` | `block` (per-z) | `full` (cross-z; default in the class and the YAML). With `full` and several data sets the data vectors are appended and one joint covariance is used (`_build_joint_covariance`): stat + syst block-diagonal per data set, emulator covariance full in (z, k) within and between data sets (`_emulator_cross_covariance`), extra (cosmic-variance) covariance full. `joint_keys` / `joint_icov_P1D_kms` hold it; analytic marginalization is not implemented for it.
- Full data vector (`data.full_P1D_kms` present, e.g. DESI DR1): a second covariance `full_cov_P1D_kms` with the same factors applied element-wise. The two code paths (per-z blocks and full) apply the factors separately: change both together.
- `log_like_rows` uses the full covariance when available and `zmask is None`; otherwise per-z blocks. `zmask` must be one redshift (`_validate_single_redshift_mask`). Residual of the full vector is `np.concatenate(predictions[key])`: data must keep per-z order matching `full_zs`/`full_k_ikms`.
- `ExternalP1DLikelihood.__init__` calls `Likelihood.set_icov(self, ...)` unbound: `set_icov` may only use attributes the external class sets (`data`, `cov_factor`, `emu_cov_type`, ...). Do not add `self.theory`/`self.args` reads outside the `emulator_covariance is None` branch.

## Parameters and priors
- `free_params`: `{name: dict}` from `theory.get_parameters()`; flat bounds must be finite (missing cosmology bounds -> set `cosmo_priors.<name>`). Values are physical; only `Fitter` handles unit-cube coordinates.
- `set_Gauss_priors`: width priority `prior_Gauss_rms * range` > `args.Gauss_priors[name]` > parameter `Gauss_priors_width`; centred on the value at setup time, i.e. BEFORE initial conditions are loaded (deliberate: a previous fit never becomes the prior).
- Parameter names are `<family>_<index>`; `cup1d.utils.utils.split_string` splits them. Pivot histories store index 0 (constant term) last (see `cup1d/models/CLAUDE.md`).
- Rejected points (outside flat bounds, star priors, hull, non-finite P1D) get `min_log_like` (-1e100), not -inf.
- Blobs: `Delta2_star`, `n_star` (+`alpha_star` when `nrun` is free) from `theory.get_blobs_dtype()`; blinding offsets come from the first data set that requests blinding.

## Analytic marginalization (YAML `analytic_marg: {family: prior width}`)
- `set_analytic_marg` (right after `set_free_parameters`): families must have `otype: const` (linear); their coefficients move from `free_params` to `marg_params`/`marg_names` (sorted by family), prior `N(0, marg_sigma^2)`, unbounded.
- `_log_like_batch` is the scoring entry of `get_log_like` and `log_prob_and_blobs_batch`: `_predict_marg` -> `_marg_templates` (`_observe` at a=0 and unit vectors; exact since linear) -> `_marg_solve` (F, g, best, cov) -> `_marg_log_like` (= log L(a=0) + g'best/2 - ln det F/2).
- `get_chi2` returns the chi2 at the conditional best fit (`profile=True`); `predict_batch`/`get_p1d_kms` without the coefficients fill in the conditional best fit; `marginalized_coefficients(point)` gives mean/cov.
- `ExternalP1DLikelihood` (Cobaya route) does not support it. Validation: `scripts/validation/hcd_analytic_marg/`, `tests/test_analytic_marg.py`.

## ICs
- File chosen by `cup1d.utils.ic_files.resolve_ic_file(args)`: variation file, then baseline `<data>_<emu>_ic_<type>.npy` in `data/ics`, then `file_ic`. A dict with `"pnames"` = at-a-time fit (`set_ic_from_z_at_time`), else global (`set_ic_global`). Values are converted between otypes (`cup1d.utils.otypes`).

## Pitfalls
- Resolution (`R_coeff_*`) is applied only if such names are in the parameter point (`models/observation.py`); with `syst_data_labels` set, other data sets get them stripped (`_dataset_params`). Groups of data sets sharing a fine grid get the contaminated P1D once, resolution per data set.
- `_union_grid` and the rebinning grids are cached at first use; rebuild the `Likelihood` after changing data or `k_rebin_*` settings.
- Data readers that do not pass `cov_stat` leave `cov_stat_P1D_kms == []`; `set_icov` indexes it per redshift.
- Tests: `tests/test_dr1_tutorial.py` (regression, `external_model`), `tests/test_forecast_truth.py`.
