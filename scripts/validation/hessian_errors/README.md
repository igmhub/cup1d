# Errors at the minimizer (exact JAX Hessian) against chain posteriors (2026-12-15)

`Fitter.estimate_mle_errors(method="exact")` (JAX backend) uses the exact Hessian of -ln P by
automatic differentiation (`CompiledResiduals.hessian`, forward over reverse; 13 s to compile on a
login-node CPU, 0.2 s per evaluation) and the exact Jacobian of Delta2_star, n_star
(`CompiledResiduals.star_jacobian`). `tests/test_jax_hessian.py`: it equals central differences of
the exact gradient. The baseline `gauss_newton` already uses the exact JAX Jacobian (problem #18 only
concerns the NumPy finite differences).

- `compare_errors.py`: at the minimizer of each finished mock chain (Mock table production chains),
  Gauss-Newton, exact Hessian, and exact Hessian without the flat-prior curvature, against the chain
  standard deviations. Output `$SCRATCH/hessian_errors/errors.json`, log `$SCRATCH/hessian_errors.log`.
- `hessian_at_mean.py`: the exact Hessian at the chain's posterior mean (`$SCRATCH/hessian_errors/at_mean.json`).
- `ellipses.py`: 2D figures, chain 68/95% contours against the exact-Hessian Gaussian at the minimizer, for
  Δ²★-n★ and As-ns (`$SCRATCH/hessian_errors/ellipses_{star,As_ns}.png`, numbers in `ellipses.npz`).

Decision (2026-12-16): the default `errors.method` is `auto`, i.e. the exact Hessian with JAX and
Gauss-Newton only with NumPy.

## Results (sigma at the minimizer / chain standard deviation)

| chain | chain σ(Δ²★) | chain σ(n★) | GN Δ²★ | GN n★ | exact Δ²★ | exact n★ | exact, no flat prior Δ²★ | n★ |
|---|---|---|---|---|---|---|---|---|
| mpg_central | 0.0427 | 0.0377 | 0.93 | 0.95 | 1.01 | 1.04 | not convex | |
| mpg_seed | 0.0431 | 0.0373 | 0.96 | 0.94 | 1.13 | 1.04 | not convex | |
| mpg_curved | 0.0423 | 0.0400 | 0.78 | 0.74 | 0.78 | 0.70 | 1.08 | 1.06 |
| mpg_growth | 0.0429 | 0.0399 | 0.72 | 0.68 | 0.72 | 0.64 | not convex | |
| mpg_neutrinos | 0.0442 | 0.0398 | 0.70 | 0.64 | 0.70 | 0.62 | not convex | |
| mpg_reio | 0.0373 | 0.0357 | 0.78 | 0.92 | 0.85 | 1.08 | not convex | |
| mpg_running | 0.0437 | 0.0404 | 0.76 | 0.70 | 0.75 | 0.66 | 1.09 | 0.96 |
| nyx_central | 0.0446 | 0.0372 | 0.71 | 0.80 | 0.68 | 0.77 | 0.96 | 1.32 |
| nyx_seed | 0.0429 | 0.0401 | 1.00 | 0.77 | 0.96 | 0.72 | not convex | |
| nyx_cgan_base | 0.0409 | 0.0335 | 1.33 | 1.19 | 1.25 | 1.03 | 2.04 | 1.71 |
| nyx_cgan_val | 0.0423 | 0.0319 | 0.68 | 0.74 | 0.69 | 0.74 | 0.98 | 1.29 |
| sherwood | 0.0468 | 0.0413 | 0.72 | 0.83 | 0.74 | 0.72 | not convex | |
| accel2 l160_r25 | 0.0460 | 0.0472 | 1.11 | 0.59 | 1.15 | 0.63 | not convex | |
| accel2 l320_r50 | 0.0276 | 0.0228 | 1.08 | 1.26 | 1.16 | 1.53 | not convex | |

- Exact Hessian and Gauss-Newton agree within ~10% (the second-order residual term is small): the
  curvature estimate is not the limitation.
- At the mpg_central and mpg_seed minimizers (older minimizer) the errors match the chains within
  ~5-13%. At the least-squares minima of the other chains they are ~25-35% too small (median ratio
  0.77 for Δ²★, 0.72 for n★), mostly along IGM, HCD and As directions (per-parameter ratios down to
  0.5-0.6).
- Without the flat-prior curvature the minimizer is a saddle in 9 of 14 chains (parameters pinned at
  prior edges); where it is convex, the widths are closer to the chains (0.96-1.09) for most.
- At the chain's posterior mean the exact Hessian has eigenvalues down to -300 to -900: the posterior is
  strongly non-Gaussian across its bulk (curved, flat-bottomed directions), so no curvature at one
  point reproduces its widths. Gaussian errors at the minimum are a quick estimate (±30%), not a
  substitute for the chains.
- The chains have steps/τ 10-13: their widths carry a few-% Monte Carlo error, not 30%.
