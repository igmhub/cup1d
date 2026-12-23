# cup1d/models

(The HCD subfolder may have uncommitted work in progress; this describes the committed design.)

## Modules
- `history.py` `CoefficientHistories`: base of every IGM/contaminant model. Families (`tau_eff`, `f_Lya_SiIII`, `HCD_damp1`, `R_coeff`, ...) are polynomials in `ln((1+z)/(1+z_0))` (`ztype: pivot`) or node interpolations (`interp_lin`, `interp_spl`, `interp_smspl`), optionally exponentiated (`otype: exp`). Key methods: `set_coefficients`, `get_value`, `get_value_batch`, `get_coeff`, `set_params`, `get_parameter(s)`, `reset_coeffs`. `DEFAULT_PIVOT_Z = 3.0`.
- `observation.py` the observed-P1D formula, shared by native `Theory` and `ExternalP1DLikelihood`: `apply_observation_model` = `(C_HCD * C_mul_metals * IC_corr * P1D + C_add_metals) * C_res`; `apply_resolution`, `dataset_nuisance` (strip `R_coeff_*` for data sets not in `syst_data_labels`), `without_resolution`.
- `igm/model_igm.py` `IGM`: builds `F_model` (`mean_flux_class.MeanFlux`, `tau_eff`), `T_model` (`thermal_class.Thermal`, `sigT_kms`, `gamma`), `P_model` (`pressure_class.Pressure`, `kF_kms`) in `self.models`; `get_igm` loads fiducial histories from LaCE simulations (`label_mF`/`label_T`/`label_kF`, default `mpg_central`); `set_priors` derives IGM flat priors from the training simulations; `set_fid_igm(zs)` caches fiducial histories. `base_igm.IGM_model` base class; `literature.py`, `mean_flux_measurements.py` external data for plots.
- `contaminants/model_contaminants.py` `Contaminants`: chooses metal and HCD models from `fid_cont`:
  - `metal_model_type: McDonald` (default) -> `metals/si_mult.SiMult` (multiplicative) + `metals/si_add.SiAdd` (additive); `SiVid` -> `metals/si_vid_final.SiVid` + `SiAdd`; `Kaiser` -> `metals/si_kaiser.SiKaiser` only (additive, needs ForestFlow metal moments).
  - `hcd_model_type: new_rogers` (default) -> `HCD/hcd_model_rogers_class.HCD_Model_Rogers`; `BOSS` -> `HCD/hcd_boss.HCD_BOSS`. (`HCD/hcd_model_McDonald2005.py` is not wired in.)
  - `get_contamination(...)` returns `cont_mul_metals`, `cont_add_metals`, `cont_HCD`, `IC_corr` per redshift; `ref_nyx_ic_correction` when `ic_correction: true`.
- `contaminants/model_systematics.py` `Systematics` wraps `contaminants/resolution.Resolution` (`R_coeff`; `resolution_correction` = `exp(x)` or `1+x`, `x = 2 R_coeff R(z)^2 k^2`, `R(z)` from `get_Rz_Naim`). `contaminants/base_contaminants.Contaminant` is the base of every contaminant.
- `arinyo.py` `ArinyoHistories(CoefficientHistories)`: the 8 Arinyo coefficients as free histories for `emulator_label: arinyo_direct` (section `fid_arinyo`; stored as `model_igm.models["A_model"]`). `get_arinyo(name, z, like_params)` restores the negative sign of `bias`/`bias_eta` (sampled as `ln|b|`); fiducials and flat priors from the training simulations (`data/arinyo/training_arinyo.json`, `load_training_arinyo`), widened by `prior_width_factor`.
- `metals/_common.py` line data helpers (`vel_diff`, `rstrength`, `line_data`).

## How values flow
- Model construction gets `free_param_names` (all free names) plus the YAML section; each model keeps only its own families (`list_coeffs`). `n_pars[family]` = number of free `<family>_<i>` names; families with none keep one fixed coefficient (fiducial or `fixed_values`).
- Sampled IGM values are multipliers of the fiducial simulation history: e.g. `tau_eff(z) = get_value(...) * fid_interp["tau_eff"](z)`; `tau_eff` defaults to `otype: exp` (sampled value is a log; 0 = fiducial), the other IGM families to `const` around 1.
- Contaminant amplitudes such as `f_Lya_SiIII`, `HCD_damp*` are logs (`otype: exp`) by default; "switched off" `fixed_values` are large negative logs (-10 for `f_*`/`HCD_damp*`, -20 for `b_*`). `cup1d/utils/otypes.py` converts saved fits/ICs between otypes (`convert_otype`, `history_otype`, `legacy_otype`).
- Every model accepts scalars (one point) or `(n_batch,)` columns (`cup1d.utils.batch.as_columns`); outputs are `(n_k,)` or `(n_batch, n_k)` per redshift. Keep both paths when editing.

## Pitfalls
- Pivot histories store coefficient index 0 (the constant term) LAST: `coeff[-(ii+1)]` in `set_coefficients`/`get_coeff`. Interpolated histories store node `i` at index `i`.
- `get_coeff` requires either none or all `n_pars[family]` coefficients of a family in `like_params` ("number of params mismatch").
- Resolution is applied only when some `R_coeff_*` name is in the parameter point (`apply_observation_model`); a nonzero `fid_syst.fixed_values.R_coeff` with `n_R_coeff: 0` therefore has no effect.
- Default otypes/ztypes when the YAML omits them differ by place: `Contaminants` -> `exp` (`HCD_const*` -> `const`), `ztype` -> `pivot`; `IGM` -> `tau_eff` `exp`, others `const`, `ztype` -> `pivot`. The CM2026 defaults set them explicitly.
- Adding a family: YAML (`n_<f>`, `<f>_ztype`, `<f>_otype`, `flat_priors`, `fiducial_values`, `fixed_values`) in BOTH defaults files, the model's `list_coeffs`, and a LaTeX label in `cup1d/utils/various_dicts.py::param_dict` (built for node indices 0-10 for IGM, 0-11 for metals); `Fitter.__init__` indexes `param_dict[name]` and raises `KeyError` for missing names.
- IGM flat priors are NOT in the YAML: `IGM.set_priors` computes them from LaCE training histories (knobs `priors`, `prior_percentile`, `prior_margin`, `prior_slope_factor`, `tau_prior_rescalings`). `prior_range: training`: bounds per node, the whole training range of the emulator input at every redshift (`IGM.set_training_priors`).
- Kaiser options (`kaiser_dv_max_kms`, `kaiser_damping`) and `beta_*`/`sig_*` families matter only with `metal_model_type: Kaiser` (`cup1d/configuration/checks.py` warns otherwise).
