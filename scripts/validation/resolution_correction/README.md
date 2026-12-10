# Emulator resolution correction: test on nyx_central

Question: the MPG training boxes (LaCE, MP-Gadget, 59 kpc/h by box / particles) are coarser
than Nyx (20 kpc/h) and the accel2 mock (l160_r25, 26 kpc/h). Does a resolution correction of
the emulator, measured on the ACCEL2 frontier grid, fix the single-box mocks? Tested on
nyx_central (DR1 + hires, DR1 contaminants, mock multiplied by the Nyx team's IC correction C,
cosmic variance of the box in the covariance).

## The correction (`cup1d/theory/resolution_correction.py`)

The emulated P1D (and the metal moments) are multiplied by exp(S(k, z)), with
S = ln[P(26 kpc/h) / P(52 kpc/h)] fitted on the ACCEL2 L160 pair r50/r25
(`scripts/validation/accel2_convergence/accel2_resolution.py`):

    S(k, z) = L / (1 + exp(-B (ln k - ln k_t))) + C k^2,   k in 1/Mpc

with ln L, ln k_t, ln B, ln C quadratic in y = ln((1 + z) / 4) (12 coefficients), plus a common
zero-mean large-scale template in the fit that is not part of the correction. z is clipped to
2-5. YAML: `emu_resolution_correction: null | accel2_r50_r25 | accel2_r50_r25_samemf`
(Emulator group; default null). Two readings of how the ACCEL2 P1D were made:

| form | assumption | large scales | residuals (k > 0.3/Mpc) |
|---|---|---|---|
| `accel2_r50_r25` (case A) | each run at its own mean flux | per-z mean-flux shift fitted jointly through d ln P / d ln F̄ (mpg_central), not part of the correction | 0.2-0.3% rms |
| `accel2_r50_r25_samemf` (case B) | both runs rescaled to the same mean flux (ACCEL2 paper, Eq. 5) | offset kept as an amplitude D(z), quadratic in y, added to S | 0.15-0.32% rms |

exp(S) at k = 0.1, 1, 3.5/Mpc: case A 1.002, 1.058, 1.165 (z = 2.2); 1.011, 1.090, 1.245 (3.0);
1.031, 1.157, 1.452 (4.2). Case B: 1.046, 1.092, 1.208 (z = 2.0); 0.954, 1.035, 1.182 (3.0);
0.893, 0.988, 1.213 (4.0). Checked in the likelihood: the model P1D with / without the option is
exp(S) to 1e-4 in the DESI bins and to 0.1-0.3% in the wider hires bins (bin averaging).

## Results (2026-12-10)

**IGM-only fits at the true cosmology** (`nyx_resolution_test.py`, mean flux at the simulation's;
802 points; contaminants and systematics null in mock and model):

| χ² | no correction | case A | case B |
|---|---|---|---|
| kF free (4 nodes), T0 and γ at the recorded values | 130.6 | 1230 | 714.7 |
| σT, γ, kF free (4 nodes each) | **56.8** | 364.4 | 109.5 |

With the correction the fit cools less and smooths more: T0 1.13-1.84 (A), 0.94-1.84 (B) of the
recorded value, kF 0.60-0.80. Without it: T0 0.73-0.91, kF 0.69-0.92, γ 0.96-1.19.

**Minimizers** (DR1 contaminants, cosmology free, start from the IC-corrected best fit;
shifts in forecast σ, σ(Δ²★) = 0.0428, σ(n★) = 0.0390):

| fit | correction | χ² | Δ²★ | n★ |
|---|---|---|---|---|
| baseline (cosmology, IGM, contaminants free) | none | 4.64 | −2.02 | +0.48 |
| | case A | 20.22 | −2.14 | −1.06 |
| | case B | 10.77 | −1.06 | +0.12 |
| contaminants fixed at the truth (cosmology, IGM free) | none | 20.48 | **−0.21** | **−0.49** |
| | case A | 35.31 | +1.59 | −1.84 |
| | case B | 29.83 | +2.17 | −1.69 |

Outputs: `$SCRATCH/mocks_dr1cont_ictc_res{0,A,B}_{base,fixcont}` (logs next to them),
IGM-only fits in `$SCRATCH/resolution_test/`.

## Reading

- Both corrections act as intended, and both make nyx_central fit worse at every level
  (χ² ×2-10). At the recorded IGM the MPG emulator does not lack small-scale power with respect
  to the Nyx box: adding what a grid code loses between 52 and 26 kpc/h goes the wrong way.
  Possible reasons: MP-Gadget (SPH, resolution following the gas) at 59 kpc/h resolves the
  forest better than a grid code at 52 kpc/h, so the ACCEL2 ratio overstates the MPG deficit;
  or the IGM recorded in Nyx is defined differently from LaCE's.
- Without the correction and with the contaminants fixed at the truth, nyx_central recovers the
  cosmology (Δ²★ −0.21, n★ −0.49 σ) at χ² 20.5, about the MPG leave-one-out maximum (20.4).
  With them free, χ² drops to 4.6 and Δ²★ moves to −2.0 σ: the contaminants (HCD at z > 3
  mostly) absorb the emulator-mock mismatch and drag Δ²★. The nyx_central failure is a
  contaminant-cosmology degeneracy fed by the mismatch, not a resolution effect.
- nyx_seed, same code, resolution and IC as nyx_central but other phases, recovers the cosmology
  without any resolution correction (−0.19, −0.01 σ) even with free contaminants.
- Not adopted: `emu_resolution_correction` stays null. Next: Sherwood (SPH) and ACCEL2 l320_r50
  mocks (`docs/next_steps.md`).

## Scripts

- `nyx_resolution_test.py --stage kF|thermal --correction none|<form> [--no_hull]`: IGM-only fits
  at the true cosmology (kF nodes started from the best of a 41-point scan; the recorded kF is
  outside the training hull at low z).
- Minimizers: `scripts/validation/cosmic_variance/refit_with_cv.py <mock config> --extra_cov ...
  --igm_truth ... --start_results ... --emu_resolution_correction <form> [--fix_cont]`.
