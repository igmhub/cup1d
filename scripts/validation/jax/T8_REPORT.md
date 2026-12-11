# T8 NumPyro NUTS adapter

Status: implemented; the known-target tests pass, but the **real-baseline pilot fails the gates**. As the plan requires, that failure blocks calling NUTS production-ready for the DR1+hires baseline. JAX+emcee remains available (T9).

## Changes

- `cup1d.inference.numpyro_sampler` (optional `numpyro`):
  - `build_model`: the model samples the free unit-cube coordinates `u ~ Uniform(0, 1)` and adds one `numpyro.factor` with the strict T6 log density.
    - Outside the support the density is `-inf`; inside it is unfloored. There is never a `min_log_like` plateau.
    - NumPyro adds the logit Jacobian itself; there is no manual Jacobian and no duplicated Gaussian prior.
    - Fixed coordinates are reconstructed before every evaluation, not sampled.
  - `run_nuts`:
    - Takes one start per chain, checked to be strictly inside the cube and inside the support.
    - One PRNG key per chain, split from `PRNGKey(seed)` (`chain_keys`).
    - Warmup with a dense mass matrix, optionally initialized from a cube covariance (mapped to logit space at the mean start).
    - Chain method: `sequential`, `vectorized` or `parallel`.
    - Reverse-mode gradients by default. Forward mode is an option, but it is slower here (below).
    - Returns `(chain, draw)` arrays: draws, potential energy (transformed space), divergences, number of steps, tree depth, acceptance, energy, step size and the final inverse mass matrices.
  - `LikelihoodNuts(like, fixed=None)` binds a built likelihood. For every draw it adds the ordinary cup1d log posterior (kept separate from the potential energy), chi2, log prior, support and star blobs.
  - Diagnostics:
    - `rank_rhat`: rank-normalized split R-hat, the maximum of the bulk and folded versions.
    - `bulk_ess`, `tail_ess` (5% and 95% quantile indicators), `mcse_mean`, `e_bfmi`.
    - `summarize` (per parameter plus sampler diagnostics, including ESS per second) and `gates` (the plan's thresholds).
- `scripts/validation/jax/t8_nuts_pilot.py`: baseline pilot. Results are in `results/t8_nuts_pilot.{json,npz,log}`; star parameters are reported only through blinded summaries.

## Acceptance checks

| Check | Result |
| --- | --- |
| `JAX_ENABLE_X64=1 pytest -q tests/test_numpyro_sampler.py` | 7 passed (35 s). See the known-target checks below the table. |
| Real-baseline pilot: `t8_nuts_pilot.py results/t7_minimizer.json results/t8_nuts_pilot.npz 500 500` | **Failed the gates** (details below). |
| `JAX_ENABLE_X64=1 pytest -q` in cup1d | See `T9_REPORT.md`; run after the T9 integration. |

Known-target checks in `tests/test_numpyro_sampler.py` (4 chains × 1500 draws unless stated):
- **Flat cube:** the draws are uniform (KS test), R-hat < 1.01 and there are no divergences. This shows NumPyro adds the logit Jacobian and nothing else does.
- **Gaussian prior on bounded physical coordinates:** the draws follow the exact truncated normal (KS test) and the mean is within 4 MCSE.
- **Fixed coordinate:** it stays exactly at its value and enters the density. The free coordinate follows the exact conditional.
- **Square-root amplitude (`otype: square`):**
  - Prior only: `A = a²` follows `P(A < x) = sqrt(x)`.
  - With a likelihood on `A`: the draws of `a` match the exact quadrature posterior (KS test, and the mean within 4 MCSE). No extra Jacobian, as in emcee.
- **Hard support cut (−inf outside a half-plane, like the hull):** no draw is outside. The means equal the exact quadrature moments, and emcee on the same cube density, within 4 combined MCSE.
- **Seeds:** the same seed reproduces the run exactly, and the chains differ from each other. A start outside the support raises an error.
- **Non-mixing detection:** shifted chains give R-hat > 1.1.

Pilot results:
- **Gates:**
  - Max rank R-hat **1.61** (`tau_eff_1`, `HCD_damp3_0`, `tau_eff_2`, ...).
  - Min bulk ESS **7**, min tail ESS **13**.
  - **1997 divergent transitions** out of 2000 (498 to 500 per chain).
  - No tree-depth saturation (mean 20 steps, max 187), E-BFMI 0.95–1.02, mean acceptance 0.78, step sizes 0.06–0.16.
- **Cost:** 929 s for 4 × (500 + 500) draws, `chain_method: parallel` on 14 cores.
- **Draws:** every stored draw is inside the support. The chi2 ranges from a minimum of 808.4 to a mean of 834.6; the best fit is 785.4 and the expected mean is about 785 + 53.
- **Setup:** 4 starts drawn from the joint Gauss–Newton covariance around the T7 best fit, with log densities −420 to −521 (best fit −392.71). That covariance is also the initial mass matrix. Dense mass, target acceptance 0.8, seed 20261211.
- **Timing at the best fit, 14 cores** (log density −392.71285445244, NumPy −392.71285445241):
  - Value: 4.2 ms (1.5 s compilation).
  - Reverse-mode value and gradient: 12 ms (3.6 s compilation).
  - Forward mode: 78 ms. On 2 cores the figures are 27 ms (reverse) and 375 ms (forward), so reverse mode is the default.

Why the pilot fails (`/tmp` diagnostic over 40 pilot draws):
- Gradients are finite at every draw.
- Along random directions scaled by the posterior, the support edge is close: median **0.33σ**, 10% quantile 0.07σ. At the edge the **training hull** is the failing condition in 122 of 200 directions. The other 78 directions ended at the flat cube bounds, which NUTS cannot reach in logit space.
- The DR1+hires posterior is therefore pressed against the training-hull wall (`hull_reject: true`, margin 0.05). Almost every NUTS trajectory runs into that `-inf` wall and is truncated as divergent, so the chains random-walk.
- This is not a geometry problem a step size can fix. The plan forbids changing the support (hull or model) without a separate decision. No unexplained non-finite value was found inside the support.

## Problems recorded

None new in the code. The pilot result is recorded in `T10_REPORT.md` as the NUTS validation outcome for the baseline.

## Not done

- **Skipped:** comparison of baseline posterior quantiles with a converged emcee chain. NUTS did not converge, so a comparison would mean nothing. It is left for a NUTS run that passes the gates (T10 checks a mock whose truth is well inside the hull).
- No GPU run.
