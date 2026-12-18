# HCD prior floor (2026-12-17)

Log amplitudes (DR1 parametrization) put a flat prior on ln A down to ln A = -10 (A = 4.5e-5). Below the
amplitude the data can detect, the likelihood is flat, so the share of prior volume there is arbitrary and
sets how often the HCD terms are switched off (20-33% of the DR1 lace_mpg log chain has A < 1e-3).

`detectability.py`: A_det, where switching a family on (same A at both z nodes, the rest at the best fit)
changes the model by Delta chi2 = 1 with the likelihood covariance (data values not used).

| family | DR1 lace_mpg log | DR1 forest_mpg square | DR1+hires forest_mpg square |
|---|---|---|---|
| HCD_damp1 (LLS) | 1.27e-2 | 8.7e-3 | 8.2e-3 |
| HCD_damp2 (sub-DLA) | 3.8e-3 | 2.8e-3 | 2.7e-3 |
| HCD_damp3 (small DLA) | 1.4e-3 | 1.3e-3 | 1.2e-3 |
| HCD_damp4 (large DLA) | 1.6e-3 | 1.7e-3 | 1.6e-3 |

The model is linear in A (Delta chi2 = 0.1 at A_det / 3.2, 4 at 2 A_det). The floor is 3.3-5.6 e-folds below
A_det: with ln A in [-10, -0.03], 34-56% of the prior volume lies where the data cannot tell the term from zero.
HIRES adds almost nothing to the HCD detectability.

## Soft floor, A0 = 1e-5 (decision 2026-12-17)

Otype `exp_soft` (`cup1d/utils/otypes.py`, `SOFT_FLOOR`): HCD sampled in u = ln(A + 1e-5), A = 0 at the lower
bound; metals in log A. Configs `configs/hires/variations/{DESI_only_lace_mpg_amps_soft,DESI_only_amps_soft,amps_soft}.yaml`.
Minimizers (login node, JAX), exact-Hessian errors at each own best fit:

| run | chi2 | sigma(Delta2_star) | sigma(n_star) |
|---|---|---|---|
| DR1 lace_mpg, log (floor -10) | 676.93 | 0.0320 | 0.0127 |
| DR1 lace_mpg, soft | 676.91 | 0.0322 | 0.0130 |
| DR1 lace_mpg, square | 677.77 | 0.0310 | 0.0162 |
| DR1 forest_mpg, square | 667.31 | 0.0366 | 0.0353 |
| DR1 forest_mpg, soft (+ log metals) | 666.72 | 0.0488 | 0.0412 |
| DR1+hires forest_mpg, square | 785.39 | 0.0323 | 0.0332 |
| DR1+hires forest_mpg, soft (+ log metals) | 785.36 | 0.0354 | 0.0331 |
| DR1 paper baseline | 676.85 | 0.0299 | 0.0120 |

chi2 unchanged. The Laplace errors cannot show the prior-volume effect (it appears only when marginalizing),
so they barely move for lace_mpg; the forest_mpg changes come from the reparametrization at the best fit
(HCD amplitudes near zero, also the metals square -> log). Chains decide.

## A0 preview by reweighting (2026-12-17, `reweight_A0.py`)

DR1 lace_mpg chain with A0 = 1e-3 (`DESI_only_lace_mpg_amps_soft/lace_mpg/chain_2`, not converged, steps/tau 26),
reweighted to other floors (likelihood unchanged; ESS >= 68k of 386k). Blinded means; shifts in chain sd.

| A0 | applied to | Δ²★ | shift | n★ | shift | P(A_LLS < 0.01) z0/z1 |
|---|---|---|---|---|---|---|
| 1e-3 (chain) | all HCD | 0.515 ± 0.0415 | — | −2.309 ± 0.0298 | — | 0.24 / 0.30 |
| 3e-4 | all | 0.515 ± 0.0417 | +0.01σ | −2.313 ± 0.0297 | −0.13σ | 0.30 / 0.38 |
| 3e-3 | all | 0.515 ± 0.0415 | +0.00σ | −2.304 ± 0.0300 | +0.18σ | 0.17 / 0.21 |
| 1e-2 | all | 0.515 ± 0.0422 | +0.01σ | −2.296 ± 0.0300 | +0.46σ | 0.09 / 0.12 |
| e^-4 = 0.018 | all | 0.515 ± 0.0430 | +0.01σ | −2.291 ± 0.0298 | +0.63σ | 0.07 / 0.08 |
| e^-3 = 0.050 | all | 0.514 ± 0.0447 | −0.00σ | −2.282 ± 0.0291 | +0.93σ | 0.03 / 0.04 |
| 1e-2 | LLS only | 0.509 ± 0.0456 | −0.13σ | −2.299 ± 0.0313 | +0.35σ | 0.08 / 0.11 |
| e^-4 | LLS only | 0.507 ± 0.0470 | −0.18σ | −2.295 ± 0.0313 | +0.48σ | 0.05 / 0.08 |
| e^-3 | LLS only | 0.503 ± 0.0497 | −0.27σ | −2.288 ± 0.0309 | +0.72σ | 0.02 / 0.04 |

A larger floor does not narrow Δ²★ or n★; it removes prior weight from A ≈ 0 and moves n★ up by up to ~0.9σ
(LLS amplitude–n★ correlation r ≈ 0.5–0.6). The floor is a prior choice the result depends on.

## chi2 map and profile of f_LLS0 (2026-12-17, `chi2_map.py`, `profile_hcd.py`)

DR1 lace_mpg soft-floor chain. Profile (other 52 parameters re-minimized at fixed u, starts from the neighbouring
point and from chain samples near u): Δχ² = +2.5 to +7 everywhere from u = −6.9 (A = 0) to −1.3 (A ≈ 0.27),
noisy at a few units (local minima); +15 at u = −0.66 and +73 at u = −0.04. The best fit (u = −1.60) is a narrow
pocket about 3 below this plateau. The data prefer A ≈ 0.2 over A = 0 by Δχ² ≈ 3 at most; below A ≈ 0.2 the
region is prior-dominated. The slice through the best fit (others fixed) gives +207 at A = 0: misleading,
the other parameters compensate. n★ along the profile: −2.316 at A = 0, rising above u ≈ −1.5.

## One redshift node for every HCD family (2026-12-17, minimizer, JAX exact Hessian)

| run | χ² 2 nodes (53 par.) | χ² 1 node (49) | Δχ² | σ(Δ²★)/σ(n★) 2 nodes | 1 node |
|---|---|---|---|---|---|
| DR1 lace_mpg | 676.90 | 677.02 | +0.12 | 0.031 / 0.013 | 0.032 / 0.021 |
| DR1 forest_mpg | 666.81 | 667.91 | +1.10 | 0.062 / 0.062 | 0.038 / 0.031 |
| DR1+hires forest_mpg | 785.02 | 785.47 | +0.45 | 0.038 / 0.032 | 0.037 / 0.027 |

The data do not need HCD redshift evolution. Hessian errors are local (non-Gaussian posterior): chains decide.

## Profiles of the four HCD amplitudes, one node (2026-12-18, `profile_hcd.py`, `plot_profiles.py`)

DR1 lace_mpg, one HCD node (`DESI_only_lace_mpg_amps_soft_hcd1/lace_mpg/chain_1`, χ² 677.02), seeds from the two-node
chain. Profile points are upper bounds (local minima), noisy at ±1–2. Outputs: `$SCRATCH/out_DESI_DR1/star_comparison/profiles_hcd1/`.

| family | best-fit A | Δχ² at A = 0 | A where Δχ² reaches +4 (upper side) | flat region (data-blind) |
|---|---|---|---|---|
| LLS | ≈ 0.19 | +4.2 | ≈ 0.3 | A ≲ 0.05 (Δχ² 3–4) |
| sub-DLA | ≈ 0.002 (≈ 0) | +0.1 | ≈ 0.02 | A ≲ 0.004 |
| small DLA | ≈ 0.006 | +2.1 | ≈ 0.014 | A ≲ 0.005 |
| large DLA | ≈ 0.011 | +5.0 | ≈ 0.02 | — (A = 0 disfavoured at ~2σ) |

The data allow each amplitude over at most about a decade (DLAs: 0–0.02; LLS: 0–0.3), so the log-like part of the
soft prior (below A0 flat in A, above it flat in ln A) matters only where A0 is much smaller than that range.
