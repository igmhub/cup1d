# T0 baseline reference — DR1 + hires / forest_mpg_gp

Status: complete.

## Source and configuration

- Checkouts at baseline capture: cup1d `4f045dc6159f3370cb9bf456e6c242a0f1d148bd`, LaCE `3301009968304c62da105ef0c603fb213694c229`, ForestFlow `e615192da0df5b424a580d2058936231fefa24d4`; each is on its `jax` branch created from the active `high_res` or `hires` branch.
- Config: `configs/hires/hires_forestflow.yaml`, resolved through `Args.from_yaml` and `Analysis`. The frozen resolved configuration, all 53 ordered free parameter definitions, package versions, hashes of seven input assets, and selected data grids are in `t0_reference.json`.
- Scientific options: DESIY1_QMLE3 plus Karacayli2022, `forest_mpg_gp`, `kmax_ikms=0.07`, `n_k_emu=64`, `k_rebin_factor=32`, 32+32 split projection nodes, `emu_cov_type=full`, inverse covariance, `include_logdet=false`, no analytic marginalization, and DESI-only resolution correction. These are resolved options, not added defaults.

## Measured reference

- Initial global-fit point: chi2 `802.2335942886596`, log posterior `-401.1167971443298`.
- Joint covariance: 802 × 802, with 681 DESI and 121 hires entries. Maximum absolute cross-dataset covariance is `3.5106370868869665`; minimum eigenvalue is `0.0007573597123179309`. The full float64 covariance SHA-256 is recorded in the manifest.
- Reference points: the initial global-fit point, three seeded perturbations (two admitted, one rejected), three near-lower-bound points (one admitted, two rejected), and a deliberately out-of-bounds As point (rejected). The manifest stores support decisions, likelihood/prior/posterior, GP inputs, blobs, and binned P1D predictions for admitted points.
- The compressed `t0_reference.json.stages.json.gz` contains IGM histories, GP transformed means, physical Arinyo parameters, a sample of baseline P3D quadrature values, projected P1D, fine observation-model P1D, and data-set-specific fine P1D at admitted points. Its SHA-256 is checked by the verifier. These references use the existing forward path; no numerical formulas were changed.
- Setup took 4–5.5 seconds in measured runs; the first chi2 evaluation took 0.11–0.13 seconds. These are single-run timings, not a benchmark distribution.
- Two repeated likelihood calls after setup matched the initial chi2 to `1e-10` while `camb.CAMBparams`, `camb.get_results`, and `camb.get_background` were patched to raise if called.

## Checks run

| Check | Result |
| --- | --- |
| `python scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify` | Passed; checks configuration, assets, covariance, support, point values, binned predictions and stage-file SHA-256 against the frozen manifest. |
| `pytest -q` in cup1d | 5 passed, 1 warning in 18.95 s. Warning: the DR1 tutorial's current YAML differs from a frozen result in `hull_reject`; the test deliberately reloads the frozen configuration. |
| `pytest -q` in LaCE | 1 passed in 0.80 s. |
| `pytest -q tests/test_p1d_regression.py` in ForestFlow | 1 passed in 1.96 s. |

No checks were skipped. The first attempt to run the reference script failed because its repository-root path was one level too shallow. That path was corrected, then the script and verification passed. The JAX path has not been implemented or tested yet. The P3D capture is a representative 256-value quadrature sample; later component checks must cover the full projected P1D and posterior impact.
