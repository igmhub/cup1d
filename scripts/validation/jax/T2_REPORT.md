# T2 fixed-background primordial rescaling

Status: complete for the As/ns DR1+hires baseline.

## Changes

- LaCE owns pure NumPy/JAX-compatible primordial power and As/ns compressed-summary formulas in `lace.cosmo.rescale_cosmology`. The existing `RescaledCosmology.get_linP_Mpc_scaling` delegates to the shared power formula.
- cup1d prepares fiducial `bc` linear power on the exact DR1+hires union evaluation k grids, the fixed velocity conversion and growth, the emulator compressed summaries, and the velocity-pivot fitter summaries. A pure evaluator changes only As and ns. Setup rejects any free cosmological parameter list other than `(As, ns)` and rejects a non-`bc` species.
- The fiducial CAMB work remains in setup. The evaluator accepts scalar As/ns or matching batch vectors and contains no cosmology object or CAMB call.

## Acceptance checks

| Check | Result |
| --- | --- |
| `pytest -q tests/test_jax_primordial.py` | 1 passed, 1 warning in 5.90 s on the exact baseline union grids. At two As/ns points, NumPy and JIT JAX spectra, GP compressed inputs and fitter star summaries matched LaCE's `RescaledCosmology` within `rtol=2e-12`; JAX derivatives matched central differences within `rtol=1e-7`; scalar and batch shapes passed. The hot evaluator ran with CAMB construction/results/background entry points patched to raise. A free H0 was rejected at setup. |
| `pytest -q` in cup1d | 11 passed, 2 warnings in 21.55 s. |
| `pytest -q` in LaCE | 1 passed in 0.75 s. |
| Frozen T0 reference verification after LaCE change | Passed: initial DR1+hires chi2 stayed `802.2335942886596`, joint covariance SHA-256 and frozen stage file stayed unchanged. |

No checks failed or were skipped in the final T2 validation. One warning is the existing DR1 result-reload `hull_reject` difference; the other is the baseline emulator fine grid's small extrapolation above its training k limit before rebinning. Both warnings are present without the new numerical evaluator. T2 does not yet integrate the prepared spectra into the full JAX P1D projection; T5 and T6 own that work.
