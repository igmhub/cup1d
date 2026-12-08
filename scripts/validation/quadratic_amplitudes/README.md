# Quadratic HCD and metal amplitudes

Amplitude A = s^2 with s >= 0 (`otype: square`) instead of log amplitudes
(`otype: exp`): positive, close to linear away from 0, and an exact null at
s = 0 (a flat prior in s is ~A^(-1/2) on A; log is ~1/A, not integrable at 0).
Square defaults: square roots of `const_otype_defaults` (HCD) or exp(ln A / 2)
of the log tables (metals, `LOG_AMPLITUDE_FAMILIES` in `args.py`).

| file | amplitudes |
|---|---|
| `hires_ff_log.yaml` | log (reference; as the old `configs/hires/hires_forestflow.yaml`) |
| `hires_ff_hcdsq.yaml` | square HCD, log metals |
| `hires_ff_sq.yaml` | square HCD and metals (now `configs/hires/hires_forestflow.yaml`) |

```bash
for n in log hcdsq sq; do
  OMP_NUM_THREADS=8 python scripts/data/data_sampler.py scripts/validation/quadratic_amplitudes/hires_ff_$n.yaml \
    --stage minimize --path_out $SCRATCH/quadratic_amplitudes/$n > logs/quad_min_$n.out 2>&1 &
done
```

Adoption rule (agreed with the user): adopt if Delta2_star and n_star move by
less than ~0.1 sigma with respect to the log amplitudes.

## Results (2026-12-07, DR1 + Karacayli2022, forest_mpg_gp, hull_extend, minimizer)

Blinded star values: only differences matter; shifts in units of the
Gauss-Newton errors of the log run.

| run | chi2 | dDelta2_star | dn_star | sigma(Delta2_star) | sigma(n_star) |
|---|---|---|---|---|---|
| log | 791.48 | 0 | 0 | 0.0362 | 0.0284 |
| square HCD | 791.65 | +0.03 sigma | +0.10 sigma | 0.0336 | 0.0264 |
| square HCD + metals | 791.70 | +0.03 sigma | +0.08 sigma | 0.0335 | 0.0263 |

- Both pass; square HCD + metals adopted for the DR1 + hires baseline
  (`configs/hires/`), the DR1 + hires mocks and the DR1 + hires forecast
  (null amplitudes s = 0).
- Forecast (noiseless, `configs/forecasts/DESIY1_QMLE3_mpgcen_forest_mpg_gp_sq.yaml`):
  chi2 at the truth 2e-10 (0.097 with log metal nulls at -10 vs -20 in the truth).
- The DR1 CM2026 defaults (published analysis) keep log amplitudes.
- To confirm with chains (posteriors, convergence).
