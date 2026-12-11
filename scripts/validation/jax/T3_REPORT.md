# T3 ForestFlow GP numerical predictor

Status: complete for deterministic `forest_mpg_gp` mean inference.

## Changes

- ForestFlow exports a frozen numerical state from its trusted fitted bundle: full-precision ConstantKernel `constant_value`, six length scales, 1661 × 6 standardized training inputs, 1661 × 8 posterior coefficients (`alpha_`), target normalization, and stored input/output transformation statistics. The training nugget (`gp.alpha`) is not used as a coefficient.
- The new array-only predictor follows the existing `transf_stand` route: log-transform `Delta2_p`, standardize each input, evaluate the exact constant-times-Matérn-5/2 kernel, multiply by posterior coefficients, restore target normalization, then invert output standardization and the `bias`/`kvav` transforms. It accepts NumPy or `jax.numpy` and preserves scalar and leading batch axes.
- At zero training distance the kernel uses a safe square-root argument and the exact kernel value, avoiding a NaN first derivative without adding an epsilon to the fitted distance. No bundle, training set, or covariance was regenerated.

## Acceptance checks

| Check | Result |
| --- | --- |
| `pytest -q tests/test_arinyo_gp_numerics.py` | 2 passed in 2.45 s. Transformed inputs, posterior means and physical outputs match the existing sklearn/ForestFlow methods to `rtol=2e-12`; scalar, batch and chunk outputs agree to numerical precision. JIT JAX outputs match NumPy. Gradients are finite and agree with central differences at generic inputs and an exact stored training coordinate. |
| `pytest -q` in ForestFlow | 3 passed in 3.69 s, including the packaged P1D regression. |
| Frozen cup1d DR1+hires reference verification | Passed: initial chi2 remains `802.2335942886596`, with unchanged joint covariance and stage reference hashes. |

The first focused run had 1 failure: it required bitwise-identical scalar and batch BLAS matrix products; the observed maximum absolute difference was `4.99e-12`. The assertion was corrected to the stated numerical tolerance, after which both focused tests passed. No final checks were skipped. Second derivatives were not used or validated here; the planned curvature route uses a residual Jacobian and Gauss–Newton rather than a GP Hessian. The new state is not yet connected to the complete JAX P1D likelihood (T5–T6).
