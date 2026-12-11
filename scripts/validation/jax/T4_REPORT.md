# T4 IGM histories, contaminants and observation model

Status: complete for the DR1+hires baseline families.

## Changes

- `cup1d.numerics.observation`: `prepare_observation` freezes the baseline IGM (`tau_eff`, `sigT_kms`, `gamma`, `kF_kms`, with fiducial histories at the union redshifts), McDonald metals (`SiMult` + `SiAdd`), `new_rogers` HCD and the 11-node resolution history; `build_observation_evaluator` gives pure NumPy/JAX functions of the ordered 53-parameter array. Histories reproduce `CoefficientHistories.get_value_batch`: `interp_lin` as `np.interp` (prepared segments, clamping), `pivot` by Horner, single stored coefficients, and the `exp`/`const`/`square` transforms. Parameter order and coefficient positions come from `like.free_params` and the models' `n_pars`.
- The metal, HCD and resolution formulas moved verbatim into module functions with an `xp` argument (`si_mult_row`, `si_add_row`, `hcd_rogers_row`, `fun_damping(..., xp)`, `resolution_correction(..., xp)`). The classes call them with NumPy, so the NumPy path keeps one implementation and its values.
- The observed P1D follows `Likelihood._observe` for the shared fine grid: the group is contaminated once without `R_coeff`, then only `syst_data_labels` (DESI) receive the resolution factor. Setup rejects the IC correction, other metal/HCD models, emulator resolution correction, spline histories and more than one group.

## Acceptance checks

| Check | Result |
| --- | --- |
| `pytest -q tests/test_jax_observation.py` | 2 passed in 165.6 s. At the four admitted T0 reference points plus one random interior point, NumPy and JIT JAX histories match the IGM classes (rtol 1e-13) and the frozen T0 stage histories (rtol 1e-12); multiplicative metals, additive metals, HCD and resolution terms match `Contaminants`/`Systematics` on all 11 fine grids (rtol 1e-12); the full observation model on a synthetic P1D matches `apply_observation_model` + `apply_resolution`/`dataset_nuisance` for both data sets. Zero squared amplitudes give exactly 1 (multiplicative metals, HCD) and exactly 0 (additive metals). Changing `R_coeff` changes DESI and leaves Karacayli2022 bitwise unchanged; `resolution_keys == ("DESIY1_QMLE3",)`. JAX gradients of a weighted sum of both data sets' observed P1D, at the initial point and with every squared amplitude at 1e-3 of its prior width, are finite and match central differences (4 step sizes) in every non-cosmological free parameter to < 1e-4 of the cube-gradient norm. |
| `python scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify` | Passed: initial DR1+hires chi2 `802.2335942886596`, covariance and stage hashes unchanged after the class refactor. |
| `pytest -q` in cup1d | 13 passed, 2 warnings (the known DR1 `hull_reject` reload warning and the emulator fine-grid extrapolation warning) in 194 s. |

First runs failed twice for test-design reasons and were corrected: a bitwise comparison of the Karacayli2022 rows against the class route differed by 7e-16 relative (rounding of `mF`), now compared at rtol 1e-12 (the bitwise check is kept for the same evaluator with and without an `R_coeff` change); and a per-component relative derivative error for a small `tau_eff_1` component was dominated by finite-difference roundoff (1.0e-4), replaced by the plan's normalized cube-coordinate error with four step sizes. No checks were skipped. The emulator P1D is synthetic here; the physical P1D and its interpolation are T5.
