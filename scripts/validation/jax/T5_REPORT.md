# T5 ForestFlow projection, interpolation and rebinning

Status: complete for the DR1+hires `forest_mpg_gp` baseline grids.

## Changes

- ForestFlow: the Arinyo `D_NL` and P3D factors are module functions (`arinyo_nonlinear_correction`, `arinyo_p3d_terms`) used by `ArinyoModel.nonlinear_correction`/`kernel_terms`; `P1DIntegratorKMu.integrate` takes an optional `xp`. NumPy results are unchanged.
- cup1d `cup1d.numerics.projection`: setup reads the union emulator grid (11 redshifts x 64 k), the fixed fiducial `M(z)`, the 32+32 split Gauss–Legendre nodes/weights (`k_perp` 1e-4–100/Mpc, split 0.4/Mpc) from the configured integrator, ForestFlow's own cached fiducial linear power on those nodes (the same 2000-point tabulation the NumPy route uses), the fiducial growth rate, the frozen GP state (T3), one not-a-knot cubic-spline operator per redshift from the 64-point emulator grid to the 1837–3080-point fine grid, and the `Rebinning` weight matrices. Evaluation: T2 primordial summaries and T4 IGM histories -> six GP inputs -> Arinyo -> P3D with `fid_linP * primordial_ratio` -> fixed-weight projection -> `M` -> `exp(B ln P)` -> T4 observation model -> rebinning. No cosmology object, cache, SciPy call or host callback remains in the evaluation; one emulator projection serves both data sets (shared rows), and each data set keeps its own resolution routing and binning.
- Invalid projected rows are flagged (`p1d_valid`) and their logarithm uses a safe argument; T6 turns the flag into rejection.

## Acceptance checks

| Check | Result |
| --- | --- |
| `pytest -q tests/test_jax_projection.py` | 3 passed in 31.6 s. At the four admitted T0 reference points, NumPy and JIT JAX (CAMB entry points patched to raise) match the frozen P3D quadrature sample, projected P1D, Arinyo coefficients, group fine P1D, each data set's fine P1D, binned predictions (all rtol 1e-9), emulator inputs and star blobs (rtol 1e-12). The spline operator reproduces `interpolate_p1d` on all 11 fine grids (rtol 1e-11). Batch vs single points (rtol 1e-11) and permuted batch rows (rtol 1e-12) agree. The jaxpr contains no callback. Repeated JIT gradients of a weighted sum of all binned predictions in cube coordinates are finite, identical, and match central differences for all 53 parameters to < 1e-4 of the gradient norm. |
| Smoke comparison at the initial point (`scratchpad smoke_t5.py`) | Max relative deviation from the T0 stages: NumPy P3D 1.5e-11, projected P1D 1.7e-12, fine 1.7e-12, binned 1.3e-12; JIT JAX P3D 5.0e-11, projected 5.4e-12, binned 4.1e-12. |
| T0 frozen verification after the ForestFlow refactor | Passed: chi2 `802.2335942886596`. |
| `pytest -q` in cup1d | 16 passed, 2 known warnings, 227 s. |
| `pytest -q` in ForestFlow | 3 passed (includes the packaged P1D regression). |

The first T5 run had 1 failure caused by the test itself (setup was called inside a traced function while checking the jaxpr); moving setup outside fixed it. No checks were skipped. Quadrature/interpolation are identical to the NumPy route by construction; convergence against denser grids on DR1+hires is a T10 item. The P3D comparison covers the stored 256-value sample; the full projected P1D, fine and binned predictions are compared everywhere.
