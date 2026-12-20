# cup1d/theory (+ cup1d/emulator)

## Modules
- `factory.py` `set_theory(args, emulator, free_parameters, use_hull, fid_or_true="fid"|"true", zs)`: builds `IGM`, `Contaminants`, `Systematics` from `args.fid_*` (or `args.true_*` + `true_cosmo_label`), wraps the emulator, constructs `Theory`, `set_fid_cosmo(zs)`, `model_igm.set_fid_igm(zs)`; ForestFlow gets `emulator.set_cosmology(fid cosmo)`. The "true" ForestFlow theory uses `emulator.independent_copy()` so it does not change the fiducial one's cosmology.
- `theory.py` `Theory`:
  - `set_fid_cosmo(zs, cosmo_label)`: the one CAMB run (`lace.cosmo.cosmology.Cosmology`); stores `fid_cosmo` = `zs` (+`z_star` added), `cosmo`, `linP_Mpc_params`, `dkms_diMpc`, `linP_params`; builds `training_domain` (`TrainingDomain`) and calls `set_cosmo_priors`.
  - `get_cosmology(like_params)`: `RescaledCosmology` of the fiducial (cheap) if only primordial parameters change; on `IncompatibleBackgroundError` a full new `Cosmology` (CAMB per point; slow).
  - `get_emulator_calls(zs, like_params, ...)`: per-point cosmology -> `BaseCosmology.get_linP_Mpc_params_for_cosmologies` + `get_dkms_dMpc_for_cosmologies` -> `emulator_inputs`. Returns `(emu_call, dkms_diMpc, blob)`.
  - `get_p1d_kms(zs, k_ikms, like_params, k_ikms_emu, emulator_inputs, emulator_P1D_Mpc, ...)`: P1D_Mpc on the emulator grid -> x `M = dkms_diMpc` -> NaN for non-admissible rows (`admissible_p1d`) -> `interpolate_p1d` to `k_ikms` -> `models.observation.apply_observation_model`. One point = batch of one.
  - `is_admissible` (scalar path): `admissible_inputs` -> `use_star_priors` -> training hull. `Likelihood._admissible_rows` is the batch equivalent.
  - `emulate_p1d_Mpc_rows`: LaCE `p1d_Mpc`, or ForestFlow with per-point cosmologies; uses `p1d_and_metal_moments_Mpc` when `Si_kaiser` is active.
  - `get_parameters()`: parameter dicts for cosmology (`As`, `ns`, `nrun`, `mnu`, `H0`, ...) + every IGM/contaminant/resolution coefficient; `set_cosmo_priors`, `get_blob(_for_parameters)`, `get_star_params(_for_parameters)`, `set_blob_names`, `get_blobs_dtype`.
  - `cosmology_domain(...)` (module function, `DOMAIN_PARAMETERS`) declares admitted background ranges to lya_interface.
- `emulator_inputs.py` `emulator_inputs` (cosmology + IGM -> `Delta2_p`, `n_p`, `alpha_p`, `mF`, `gamma`, `sigT_Mpc`, `kF_Mpc`, `lambda_P`, `kF_filt_Mpc`; adds `mF_fid`), `admissible_inputs`, `POSITIVE_INPUTS`; `filtering_factor(cosmo)`, `filtering_input` (forest_mpg7: kF_filt from the sigT history at 8 Gauss-Legendre nodes per z up to 4.5, `get_emulator_calls` passes one factor per point). The prepared NumPy/JAX path: `cup1d/numerics/filtering.py`.
- `projection.py` P1D interpolation in (ln k, ln P) (`interpolate_p1d`, `interpolate_signed`), ForestFlow/Arinyo projection (`make_integrator`, `fused_projection_Mpc`, `project_fused`, `project_metal_moments`, `emulate_request`), and the external-theory contract (`PredictionRequest`, `PredictionGroup`, `PredictionContext`, `InvalidPrediction`, `fingerprint`).
- `cosmology.py` `set_cosmo(label)` (LaCE labeled cosmologies; used by postprocessing/mocks); `linear_power.py` `get_linP_params` (helper, not on the main path).
- `cup1d/emulator/factory.py` `Emulator` (one batched interface over LaCE GP and ForestFlow; attributes `forestflow`, `batches`, `suite`, `kmin_iMpc`/`kmax_iMpc`, `zmin`/`zmax`, `check_redshifts`), `set_emulator`, `as_emulator`, `check_emulator_k_range`, `FORESTFLOW_LABELS`, `_LACE_ALIASES` (`lace_mpg` -> `CH24_mpgcen_gpr`, `lace_nyx` -> `CH24_nyxcen_gpr`). Removed labels (`forest_mpg`, `forest_mpg_cinn`, ...) raise.
- `cup1d/emulator/arinyo_direct.py` `arinyo_direct_model()`: emulator for `arinyo_direct` (inputs `Delta2_p`, `n_p`, `mF` + the 8 `ARINYO_LABELS`; no GP: `evaluate_arinyo` returns its inputs; reuses the forest_mpg_gp bundle for the projection and the emulator covariance). `emulator_inputs` reads the coefficients from `models["A_model"]`; `set_theory` builds it (no hull allowed).
- `cup1d/emulator/hull.py` `TrainingDomain` (hull + reject policy + `checks`/`outside` counters), `Hull`; `utils_sims.py` `get_training_hc(suite)`; `archive.py` `set_archive(training_set)`.

## Units and conventions
- Emulator works in Mpc: `k_iMpc = M * k_ikms`, `P1D_kms = M * P1D_Mpc`, with `M = dkms_diMpc` of the SAMPLED cosmology per point (the covariance uses the fiducial M; see likelihood).
- IGM histories are in km/s: `sigT_Mpc = sigT_kms / M`, `kF_Mpc = kF_kms * M`, `lambda_P = 1000 / kF_Mpc`.
- `emu_kp_Mpc` (emulator pivot) is distinct from `kp_kms` / `z_star` (compressed `Delta2_star`, `n_star`, `alpha_star` blobs).

## Pitfalls
- Shared with lya_interface's Cobaya theory (keep behaviour identical; it imports these): `emulator_inputs`, `admissible_inputs`, `TrainingDomain`, `Emulator`/`set_emulator`, `apply_observation_model`, `cosmology_domain`, `set_theory`, `Theory`, and from `projection.py` `PredictionRequest`/`PredictionGroup`/`PredictionContext`/`InvalidPrediction`/`make_integrator`/`project_fused`/`emulate_request` and the private `_quadrature`.
- Varying anything beyond primordial parameters (e.g. `mnu`, `H0`, `omch2`) silently switches to a full CAMB run per point.
- Priors: `As`/`ns` bounds come from the training simulations (range x `cosmo_prior_expansion`, or mean +- `cosmo_prior_nsigma` sigma) unless set in `cosmo_priors`; `nrun` = fiducial +- `nrun_prior_half_width`; background bounds only from `cosmo_priors`.
- `set_theory(zs=None)` uses a 2.0-4.5 grid and skips the emulator redshift check; `Analysis` passes the data redshifts.
- `hull_reject: false` keeps outside points (extrapolation) and only counts them (`hull_rejections`).
- The Kaiser metal model needs ForestFlow (`p1d_and_metal_moments_Mpc` raises for LaCE).
- Emulator relative covariance files are found by label: `l1O_cov_<emulator_label>.npy` (internal label, e.g. `CH24_mpgcen_gpr`).
