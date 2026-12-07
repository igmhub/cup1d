# Analytic marginalization of the HCD amplitudes: validation

With `HCD_damp*_otype: const` the Rogers+18 HCD correction
`1 + sum_i A_i(z) D_i(k, z)` is linear in the 8 amplitudes (2 redshift nodes
each), so they can be marginalized analytically (YAML `analytic_marg`,
`Likelihood.set_analytic_marg`): `P = b + T a`, prior `N(0, S)`,
`F = T' C^-1 T + S^-1`, `g = T' C^-1 (d - b)`, and

    -2 ln L_marg = chi2(a = 0) - g' F^-1 g + ln det F   (+ const)

The templates `T` are evaluated exactly (observation model at `a = 0` and at
unit vectors, one emulator call). `ln det F` must be kept: `T` depends on the
other parameters. The amplitudes are not bounded (they may be negative).

Data: DESI DR1 + Karacayli2022, ForestFlow `forest_mpg_gp` (as
`configs/hires/hires_forestflow.yaml`).

| file | role |
|---|---|
| `hires_ff_hcd_linear.yaml` | stage 1: linear amplitudes, sampled (flat priors `[0, 0.97]`, `[0, 0.37]`) |
| `hires_ff_hcd_marg.yaml` | stage 2: the same amplitudes marginalized (Gaussian widths 0.97, 0.37) |
| `stage0_exactness.py` | stage 0: exactness at fixed parameters (no fit) |
| `run_minimizers.sh` | stages 1-2: both minimizers on one compute node (alternative to the login node) |
| `run_chains.sh` | stage 3: both emcee chains (array job, debug QOS) |
| `compare.py` | minimizer and chain comparison (blinded values: only differences matter) |

Tests: `tests/test_analytic_marg.py` (DR1 + `lace_mpg`).

## How to run (from the cup1d repository, on Perlmutter)

```bash
python scripts/validation/hcd_analytic_marg/stage0_exactness.py --chain <DR1+hires chain_N> --n_points 10 --n_minimize 3 --out $SCRATCH/hcd_marg_validation/stage0
for name in linear marg; do   # login node, about ... min each
  OMP_NUM_THREADS=8 python scripts/data/data_sampler.py scripts/validation/hcd_analytic_marg/hires_ff_hcd_$name.yaml \
    --stage minimize --path_out $SCRATCH/hcd_marg_validation_ext/$name > logs/hcd_min_$name.out 2>&1 &
done; wait
sbatch scripts/validation/hcd_analytic_marg/run_chains.sh   # debug QOS, N_STEPS=5000 by default
python scripts/validation/hcd_analytic_marg/compare.py \
  log=$SCRATCH/out_DESI_DR1/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1 \
  linear=$SCRATCH/hcd_marg_validation_ext/linear/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1 \
  marg=$SCRATCH/hcd_marg_validation_ext/marg/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1 \
  --figure $SCRATCH/hcd_marg_validation_ext/star_1d.png
```

`log` is the reference run with log amplitudes (the current default).

## Results

### Stage 0 (2026-12-07, 10 points of the DR1+hires `forest_mpg_gp` chain_1)

All checks are exact to numerical precision:

| check | worst deviation |
|---|---|
| linearity, `|d chi2|` | 8.6e-12 |
| marginal likelihood, `|d(-2 ln L)|` | 5.6e-11 |
| predictions at `a_hat`, max relative difference | 8.9e-16 |
| numerical minimization: `chi2_num - chi2_hat` | 2.1e-10 |
| numerical minimization: `|a_num - a_hat| / sigma` | 1.1e-5 |

Positivity: the conditional Gaussians put much mass at negative amplitudes,
mean `P(a < 0)` per coefficient: damp1 0.00 / 0.32, damp2 0.76 / 0.21,
damp3 0.13 / 0.68, damp4 0.53 / 0.19 (nodes 0 / 1). Only `HCD_damp1` is
clearly detected; for the others the unbounded Gaussian marginalization is a
different prior from the positive flat one of the sampled runs, so stages 2-3
test whether that matters for Delta2_star and n_star.

### Stages 1-3

First minimizers (2026-12-07, without `hull_extend`, `$SCRATCH/hcd_marg_validation`):
linear amplitudes chi2 = 792.46 (log-amplitude baseline 792.48). The
marginalized one was stopped: it was 4x slower per evaluation, fixed by
stacking the templates in one emulator call (now +7%, see
`docs/lessons_learned.md`).

Rerun with `hull_extend: {n_p: 0.08, Delta2_p: 0.2}` (the 3-sigma (As, ns)
region of the DR1+hires chain_1 inside the hull) in
`$SCRATCH/hcd_marg_validation_ext` (2026-12-07, login node), blinded star values:

| run | n_free | chi2 | Delta2_star | n_star |
|---|---|---|---|---|
| log (chain_1, old hull) | 53 | 792.48 | 0.3635 | -2.3259 |
| linear | 53 | 791.94 | 0.3561 | -2.3172 |
| marg | 45 | 788.83 | 0.3266 | -2.2922 |

Marg: chi2 at the conditional best-fit amplitudes, which may be negative
(hence the lower chi2); its minimum is of the marginal posterior (with
ln det F and the Gaussian prior), a different estimator. Its star values move
by about -1 sigma (Delta2_star) and +1.2 sigma (n_star) from linear (GN
errors 0.03 / 0.021). The log run used the old hull. Chains (debug array,
job 62833761) will tell whether the posteriors differ.
