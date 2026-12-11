# T10 Scientific validation and performance release gate

Status: complete. Validated combinations are listed first, then the checks and measurements behind them. CPU only (14 of 16 cores, `taskset -c 0-13`, float64). Revisions: cup1d `jax` branch, LaCE `baecad3`, ForestFlow `9e18029`; versions jax 0.12.1, numpyro 0.22.0, numpy 2.5.1, scipy 1.18.0.

## Validated combinations

| Combination | Status | Evidence |
| --- | --- | --- |
| NumPy + emcee | Unchanged reference | The existing regressions pass (`pytest -q`). The T0 chi2 `802.2335942886596` is unchanged. A `--test` chain runs through the CLI (T9; a NaN-tau crash at the end of short chains was fixed). No converged production chain was run here. |
| JAX + emcee | **Validated as equivalent to NumPy + emcee** | Same seed and starting walkers (108 walkers × 60 steps): **bit-identical chains** (every walker step), identical acceptance (0.1616), max \|Δ ln P\| 6.4e-10, blobs equal to 4e-16. 10.8 s against 349 s (32×). CLI `--test` run passes (T9). |
| JAX minimization | **Validated** | T7: from 3 matched starts, chi2 785.32–785.49 against 785.42–785.49 with NumPy finite differences. Same bounds and support. 5–16× faster end to end. Gauss–Newton errors equal finite differences to 3.4e-6. |
| JAX + NUTS, DR1+hires data | **Not validated (gates fail)** | T8 pilot: R-hat 1.61, ESS 7, 1997 of 2000 transitions divergent. The posterior lies against the training-hull wall. Use JAX + emcee. |
| JAX + NUTS, mpg_central mock (DR1+hires grids) | **Not validated as a whole (gates fail); Δ²★ and n★ meet R-hat/ESS** | 4 × (1000 + 2000) draws in 6104 s. Max R-hat 1.043 (`kF_kms_2`), min bulk/tail ESS 129/47, 77% of transitions divergent. Δ²★ and n★: R-hat 1.008/1.009, bulk ESS 440/495, tail ESS 1143/532. Details below. |

## Numerical equivalence and derivatives (T2–T7, rerun here)

- **Stage by stage, at T0 points:** cosmology, GP, Arinyo, P3D/P1D projection, observation terms, binned model, residuals, likelihood, prior and blobs match within the T2–T6 tolerances (`T2_REPORT.md` … `T6_REPORT.md`). Every focused test passes in the current suite.
- **Mock data on the same measurements (`t10_mock_check.py`,** `results/t10_mock_check.json`): with the configuration `configs/mocks/mpg_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp.yaml`:
  - 34 points: 32 admitted, plus 2 outside the flat bounds.
  - Support decisions are identical; max \|Δ ln P\| 1.75e-9; blobs agree to 4.4e-16.
  - chi2 at the start: 9.288982095490 (NumPy) and 9.288982095383 (JAX). At the truth: 13.9967 in both.
- **Derivatives:**
  - JIT gradients of the log density (T6), residual Jacobians (T7) and Gauss–Newton curvature (T7, including the square-amplitude null) match central finite differences over several steps (< 1e-4 of the norm).
  - Gradients are finite at all 40 NUTS pilot draws checked.
  - The jaxpr has no host callback and makes no CAMB calls (T6).

## Quadrature and grid convergence on DR1+hires (`t10_validation.py convergence`)

NumPy likelihood at the T7 best fit and at 4 points scattered by the joint Gauss–Newton errors (chi2 1108–1709). Each variant is a separate analysis; the baseline settings are unchanged.

| Variant | max \|Δchi2\| (best fit) | max \|Δchi2\| (all points) | max norm of the whitened model shift | max whitened shift per bin |
| --- | --- | --- | --- | --- |
| k–mu Gauss–Legendre nodes 32+32 → 64+64 | 0.0009 | 0.006 | 4.0e-4 | 1.3e-4 |
| k_perp range [1e-4, 100] → [1e-5, 200]/Mpc | 5e-6 | 0.002 | 1.5e-4 | 4e-5 |
| `n_k_emu` 64 → 128 | 0.006 | 0.012 | 2.1e-3 | 8.5e-4 |
| `k_rebin_factor` 32 → 64 | 0.002 | 0.037 | 7.9e-3 | 2.0e-3 |

The baseline grids are converged for DR1+hires to well below 0.1 in chi2. The largest whitened shift is 0.002σ per bin. The first attempt asked for k_perp_max = 300/Mpc and **failed**: LaCE's fiducial linear-power table ends at 210/Mpc (`ValueError ... outside interpolation range`), so 200/Mpc was used.

## Performance (`t10_validation.py performance`, `results/t10_validation.json`)

| Quantity | NumPy | JAX |
| --- | --- | --- |
| Setup (Analysis: emulator, data, CAMB) | 4.0 s | +0.46 s to prepare |
| Value, first call | 77 ms | 1.54 s (compilation) |
| Value, warmed | 70 ms | 4.7 ms |
| Value + gradient (reverse mode) | — | 11.8 ms (3.7 s compilation) |
| Residual + Jacobian (`jacfwd`, 802 × 53) | ~53 × 70 ms by finite differences | 97 ms (4.3 s compilation) |
| Batch of 8 / 64 | 73 ms / 260 ms (`log_prob_and_blobs_batch`) | 14 ms / 61 ms |
| Batch of 512 | — | 441 ms (0.86 ms per point) |
| Peak RSS | 0.47 GB | 2.07 GB (process with both) |

- **Full minimization (T7):** JAX 21–41 s; NumPy 121–359 s.
- **emcee:** 32× faster per step with JAX (above).
- **NUTS on the baseline:** gates not met, so ESS per second is not meaningful (0.007 bulk ESS/s).
- Timers stop after `block_until_ready`. Compilation is reported separately; no recompilation occurs at fixed shapes.
- No GPU benchmark was run.

## NUTS on the mpg_central mock

- **Run:** `python scripts/data/data_sampler.py configs/mocks/mpg_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_nuts.yaml`. Same scientific settings as `DESIY1_QMLE3__Karacayli2022_forest_mpg_gp.yaml`; output in `mock_mpg_central/DESIY1_QMLE3__Karacayli2022/global_opt_nuts/forest_mpg_gp/chain_1/`, not committed.
- **Minimizer (JAX):** chi2 9.29 to 1.08. Least squares used all 200 steps with 182 exact Jacobians, then the Nelder–Mead check. chi2 at the truth is 14.0.
- **NUTS settings:** 4 chains, 1000 warmup + 2000 draws, `parallel`, seed 0. 6104 s on 14 cores.
- **Diagnostics:**
  - Mean acceptance 0.87, mean 48 leapfrog steps per draw, no tree-depth saturation, E-BFMI 0.82–1.05, step sizes 0.03–0.10.
  - **6158 of 8000 transitions divergent** (1467–1576 per chain). Every stored draw is inside the support.
  - Max rank R-hat 1.043, min bulk ESS 129, min tail ESS 47. The worst parameters are IGM nodes: `kF_kms_2`, `sigT_kms_0`, `tau_eff_1`, `kF_kms_3`, `gamma_0`.
- **Star parameters:**

  | | R-hat | bulk ESS | tail ESS | mean ± sd | truth | (mean − truth)/sd | Gauss–Newton σ |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | Δ²★ | 1.008 | 440 | 1143 | 0.3624 ± 0.0358 | 0.3466 | +0.44 | 0.0331 |
  | n★ | 1.009 | 495 | 532 | −2.2568 ± 0.0255 | −2.2968 | +1.57 | 0.0282 |

  The per-chain standard deviations are 0.033–0.038 (Δ²★) and 0.023–0.028 (n★). The relative error of these widths is about 3%.
- **Why the divergences:** gradients are finite at all 40 draws checked.
  - Every stored draw lies within 0.02 of a training-hull face (largest face value minus tolerance: median −0.008, at most −0.020).
  - The divergence rate rises toward the hull, from 69% in the farthest quartile of draws to 88% in the nearest.
  - Along posterior-scaled directions the support edge is a median 0.13σ away. Most of those edges (179 of 200) are cube bounds, which NUTS never reaches in logit space. The null metal and HCD amplitudes sit at a median 0.03–0.15 from cube 0.
  - So the hull truncates trajectories here as on the data, if less often. Divergence truncation does not bias the draws: the hard-cut unit test recovers the exact moments with divergences. But it slows mixing in the IGM directions.
- **Verdict:** the run is usable for the posterior widths of Δ²★ and n★, which pass the R-hat and ESS gates. It does not validate NUTS for the nuisance parameters. Meeting tail ESS ≥ 400 for every parameter at this rate (min tail ESS 47 in 2000 draws per chain) would take about 9× more draws, roughly 15 h.
- **Comparison:** `python scripts/validation/jax/compare_chain_errors.py <nuts chain_1> <emcee chain folder>` prints σ_NUTS/σ_emcee per parameter, the mean shift in emcee σ and its Monte Carlo error. Summary: `chain_1/nuts_summary.json`, copied to `results/t10_mpg_central_nuts_summary.json`; diagnostics in `results/t10_mpg_central_nuts_diagnostics.json`.

## Checks run

- `python scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify` passes (default threads).
- `JAX_ENABLE_X64=1 pytest -q` in cup1d: 29 passed (T9 run).
- `t10_validation.py`: the first convergence run failed on k_perp_max 300 (above); it was rerun with 200.

## Skipped or not done

- **Skipped:** posterior comparison of JAX+NUTS against a converged emcee chain on the DR1 data. NUTS fails its gates there.
- **Skipped:** a converged production emcee chain on the data (hours of compute; JAX+emcee is shown bit-identical to NumPy+emcee instead).
- No GPU run.
