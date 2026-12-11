# T7 JAX derivatives in the existing minimizer

Status: complete. The baseline least-squares + Nelder-Mead minimizer runs with compiled JAX residuals and exact forward-mode Jacobians. From 3 matched starts it reaches the same objective as the finite-difference NumPy route (within 0.17 in chi2), 5-16 times faster end to end. The optional L-BFGS-B adapter was added afterwards (`minimizer.method: lbfgsb`); it is slower and worse than least squares on the baseline (section below).

## Changes

- `cup1d.numerics.minimize.CompiledResiduals(like, mode="jacfwd")`: one jitted function returns the whitened residual `W (data - model)` (with `W.T W` the joint inverse covariance, plus Gaussian-prior residuals; none in the baseline), the support and the legacy log posterior. A second jitted function returns those plus the `jacfwd` Jacobian in unit-cube coordinates. The value and Jacobian are cached on the last point, so SciPy's separate `fun`/`jac` calls cost one device call; `block_until_ready` is implicit in the host transfer.
  - Outside the support (bounds, physical inputs, hull, invalid P1D) the residuals are `None`, the minimizer's wall, and the Jacobian is 0.
  - Counters: `n_value`, `n_jacobian`, `seconds`.
- `cup1d.numerics.minimize.gauss_newton_hessian(fitter, compiled, joint=False)`: Gauss-Newton curvature from the exact Jacobian.
  - Default: the convention of `Fitter._gauss_newton_hessian` (per-data-set covariance blocks; flat-prior curvature added by the caller as before).
  - `joint=True`: the joint covariance of the chi2 instead.
- `cup1d.inference.minimize.least_squares_minimize(..., jac=None)`: passes a supplied Jacobian (else `diff_step`) to SciPy. Its log reports the Jacobian source and `njev`.
- `Fitter.run_minimizer`: when `fitter.compiled_residuals` is set (default objective, no `zmask`), least squares uses the compiled residual and Jacobian, and the Nelder-Mead check uses the compiled legacy `-log posterior` (fixed coordinates of `mask_pars` respected). Admissible start, bounds, Nelder-Mead comparison, `set_mle` and saving are unchanged; the SciPy result is kept in `fitter.lsq_result`.
- `Fitter._gauss_newton_hessian` returns the JAX Gauss-Newton curvature when `compiled_residuals` is set and `zmask` is None.
- With `compiled_residuals = None` (the default) nothing changes.

## Acceptance checks

| Check | Result |
| --- | --- |
| `python scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify` | Passed with the default 16 threads: chi2 `802.2335942886596`, covariance and stage hashes unchanged. With `taskset -c 0-13` it **fails** on the exact float comparison of `minimum_eigenvalue` (1e-13 relative; chi2 802.2335942886589). The hash is unchanged; this is thread-dependent LAPACK reduction order (docs/problems.md #19). |
| `JAX_ENABLE_X64=1 pytest -q tests/test_jax_minimize.py` | 2 passed. (1) Compiled residuals equal `Likelihood.whitened_residuals` at every T0 point (max 7.9e-11) and are `None` at the same rejected points. The Jacobian matches central differences (< 1e-4 of its norm over several steps). A 15-step least squares lowers the objective and stays in bounds, and its chi2 agrees with NumPy. (2) The Gauss-Newton curvature matches the finite-difference `Fitter._gauss_newton_hessian` at a generic point. At a square-amplitude null (every node of the first square family at its lower edge), all entries outside the family agree, JAX gives exactly 0 inside it, and finite differences give a spurious diagonal of O(step) (docs/problems.md #18). |
| `JAX_ENABLE_X64=1 pytest -q` in cup1d | 27 passed, 2 known warnings (hull_reject reload, emulator extrapolation), 205 s. |
| `t7_minimizer_benchmark.py` (14 cores, `taskset -c 0-13`, MemoryMax 8G) | Results below; `results/t7_minimizer.json`, log `results/t7_minimizer.log`. |

### Full `run_minimizer` from matched starts

Starts: the IC point, and 2 points perturbed from it by N(0, 0.03) in the cube, clipped to [0.02, 0.98] (seed 2026). Final chi2 is recomputed with the NumPy likelihood. Times are end to end, LSQ plus the Nelder-Mead check. JAX compilation and the first Jacobian took 6.0 s once, before the runs.

| start | backend | LSQ chi2 | LSQ nfev / njev | LSQ status, optimality | final chi2 | total s (NM s) |
| --- | --- | --- | --- | --- | --- | --- |
| IC (802.23) | JAX | 793.376 | 33 / 13 (+12 compiled value+Jacobian calls, 1.0 s device) | 4 (ftol & xtol), 23 | 785.426 | 41 (40) |
| IC | NumPy | 793.339 | 654 calls / 12 | 3 (xtol), 2.4e7 | 785.428 | 208 (193) |
| perturbed 0 (1061.2) | JAX | 786.164 | 46 / 23 | 2 (ftol), 2.3 | 785.468 | 21 (18) |
| perturbed 0 | NumPy | 801.897 | 889 calls / 16 | 4, 87 | 785.418 | 359 (336) |
| perturbed 1 (913.5) | JAX | 785.695 | 40 / 19 | 2 (ftol), 0.68 | 785.324 | 22 (20) |
| perturbed 1 | NumPy | 786.346 | 232 calls / 4 | 3 (xtol), 5.4e7 | 785.490 | 121 (115) |

- **Objective:** all 6 runs end at chi2 785.32-785.49, and the hull reports every endpoint inside. Least squares alone gets lower with JAX from both perturbed starts: 786.16 against 801.90, and 785.69 against 786.35. NumPy's large `optimality` values come from finite-difference Jacobians that are noisy near the hull wall.
- **Bounds and support:** every endpoint is inside the flat bounds and the training hull. SciPy's `active_mask` is empty in all runs. Parameters within 2% of a flat bound:
  - JAX IC: `tau_eff_3` (lower, 1.7%).
  - NumPy IC: `tau_eff_3` (1.7%) and `HCD_damp4_1` (lower, 1.9%).
  - JAX perturbed 0: `tau_eff_3` (1.5%) and `HCD_damp2_0` (1.9%).
  - The other runs: none.
- **Evaluation counts:** JAX least squares makes 34-47 value calls and 12-23 value+Jacobian calls. NumPy makes 232-889 likelihood calls, of which 53 go to each finite-difference Jacobian.
- **Remaining cost:** Nelder-Mead now dominates the JAX runs (5 ms per evaluation, a few thousand evaluations). With NumPy, least squares took 6-23 s and Nelder-Mead 115-336 s.
- **IC start:** in both backends least squares stops 8 chi2 above the final point and Nelder-Mead finds the rest. Least squares is not converged there (optimality 23), so the Nelder-Mead check is still needed.
- **Gauss-Newton errors at the JAX best fit:**
  - JAX against the finite-difference `p1d_blocks` errors (each with the flat-prior term): max relative difference 3.4e-6.
  - The joint-covariance version moves the `R_coeff_*` errors by up to 16%. The per-data-set convention ignores the DESI x hires cross-covariance that the chi2 uses (docs/problems.md #17). The default convention is kept.

## Follow-up: L-BFGS-B

- **Code:** `minimizer.method: lbfgsb` (JAX backend only) runs SciPy's bounded L-BFGS-B on `0.5 |r|^2` with the reverse-mode gradient of `CompiledResiduals.cost_and_gradient`, then the usual Nelder-Mead check (`minimizer.check_nelder_mead`). Rejected points get the least-squares wall cost and a zero gradient. `minimizer.lbfgsb_maxiter` defaults to 2000.
- **Test:** `tests/test_jax_minimize.py::test_lbfgsb_gradient_and_short_run`. The gradient equals `J^T r` from the forward Jacobian to 1e-8, the masked-coordinate gradient is checked, rejected reference points return `(None, None)`, and a 30-iteration run lowers chi2 and matches the NumPy chi2 to 1e-9. Passed (28.6 s).
- **Benchmark:** `JAX_ENABLE_X64=1 taskset -c 0-13 python scripts/validation/jax/t7_lbfgsb_benchmark.py results/t7_minimizer.json results/t7_lbfgsb.json`, from the same 3 starts, compared with the stored least-squares JAX runs.

  | start | L-BFGS-B alone: chi2, s, iterations, calls (rejected) | L-BFGS-B + Nelder-Mead: chi2, s | least squares + Nelder-Mead: chi2, s |
  | --- | --- | --- | --- |
  | ic | 788.99, 37, 93, 1229 (461) | 785.38, 115 | 785.43, 41 |
  | perturbed_0 | 787.00, 1.7, 15, 31 (4) | 785.49, 52 | 785.47, 21 |
  | perturbed_1 | 788.48, 1.4, 12, 23 (4) | 785.28, 61 | 785.32, 22 |

- **Why:** L-BFGS-B stops on the relative-reduction test with projected gradients of 9-51. It stalls against the training-hull wall, where the cost jumps to the wall value and the line search cannot follow the curved hull boundary. Least squares (with `x_scale="jac"`) moves along the wall better.
- **Verdict:** working, but not better. Least squares stays the default; L-BFGS-B is available for comparisons. Near-bound parameters (2%) at the L-BFGS-B+NM optima: `tau_eff_3`, `HCD_damp4_1` (lower bounds), the same as for least squares.

## Problems recorded

docs/problems.md #17 (Gauss-Newton ignores the cross-covariance), #18 (finite-difference curvature at a square-amplitude edge), #19 (T0 verify thread-dependent).

## Not done

- `jacrev` is available but not used: about 1 s per Jacobian, against 75 ms for `jacfwd` (T6 prototype).
- No GPU benchmark.
