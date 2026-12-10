# Roadmap: DESI DR1 + high-resolution P1D paper

Data: DESI DR1 QMLE3 P1D + Karacayli et al. (2022) high-resolution P1D
(`configs/hires/`: `kmax_ikms: 0.07`, resolution nuisance on DESI only). The
path mirrors the DESI DR1 P1D cosmology analysis (Chaves-Montero+26, CM2026;
`configs/cm2026/`, recipe in `scripts/data/HOWTO_baseline.md`). Main emulator:
ForestFlow GP (`forest_mpg_gp`); LaCE GP (`lace_mpg`) as the DR1 reference.

Keep this file current: tick items, add the run folder (`$SCRATCH/out_DESI_DR1/...`)
and a one-line result. Validation studies live in `scripts/validation/<topic>/`.

## Validation targets (forecasts and mocks)

What a forecast or mock must recover, in this order of importance:

1. **Delta2_star and n_star**: required. A bias here is a failure to fix.
2. **Mean flux, T0 and gamma** (IGM histories vs z): checked and reported,
   but a failure is acceptable for now.

Other parameters (kF, contaminants, resolution, HCD) are nuisances: they are
not validated individually. Check a minimizer result with
`python scripts/validation/recovery_targets.py <chain_N>/minimizer_results.npy`.

## 1. Forecasts (data vector from the emulator, centre of parameter space) — DONE 2026-12-09

Truth: mpg_central cosmology and IGM, no noise. Minimizer first (must recover
the truth with chi2 ~ 0), then sampler. Compares the constraining power of
each setup in ideal conditions.

- [x] DR1 covariance, `lace_mpg` (minimizer, quadratic HCD, 2026-12-07,
  `$SCRATCH/forecasts_hcdsq/forecast_DESIY1_QMLE3/global_opt/lace_mpg/chain_1`):
  chi2 0.085; Delta2_star, n_star, mF, T0, gamma within 0.01 sigma;
  sigma(Delta2_star) 0.0245, sigma(n_star) 0.0103. Sampler pending.
- [x] DR1 covariance, `forest_mpg_gp` (minimizer, 2026-12-07,
  `$SCRATCH/forecasts/forecast_DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_2`):
  chi2 0.08 (0.098 at the truth, 681 points); Delta2_star +0.01 sigma,
  n_star +0.02 sigma; mean flux, T0, gamma within 0.01 sigma at every z;
  sigma(Delta2_star) 0.0292, sigma(n_star) 0.0093. Same with quadratic HCD
  (`$SCRATCH/forecasts_hcdsq/...`). Sampler pending.
- [x] DR1 + hires covariance, `forest_mpg_gp` (minimizer, quadratic HCD,
  2026-12-07, `$SCRATCH/forecasts_hcdsq/forecast_DESIY1_QMLE3__forecast_Karacayli2022/global_opt/forest_mpg_gp/chain_1`):
  chi2 0.084 (802 points); all targets within 0.02 sigma;
  sigma(Delta2_star) 0.0268 (-8% vs DR1), sigma(n_star) 0.0090 (-3%).
  Sampler pending.
- [x] Realistic contaminant truth, forest_mpg_gp, square amplitudes,
  extended hull, minimizer + 30000-step chains (2026-12-09,
  `$SCRATCH/forecasts_hcdtest/sq_{dr1cont,basecont}_*`, burn-in >= 3 tau):
  n_star - truth +0.11 sigma (DR1, DR1 truth), +0.02 sigma (DR1 + hires, DR1
  truth), -0.13 sigma (DR1 + hires, DR1 + hires truth); Delta2_star within
  0.2 sigma. The n_star bias of the null-contaminant forecasts (+1.4-1.8
  sigma, amplitudes at A = 0) is a prior-volume effect of that truth: the
  model is kept. Chains good to ~0.15 sigma (tau ~ steps/10, a lower bound).
  `predict_shift.py` overpredicted (+0.76 / +0.25 / +0.12 sigma): only a
  qualitative indicator of prior-volume effects; not run again for DR1 + hires.
- [x] Gain from hires (same truth): sigma(Delta2_star) 0.0528 -> 0.0428
  (x0.81), sigma(n_star) 0.0436 -> 0.0390 (x0.90), Delta2_star-n_star area
  x0.79 (correlation -0.38 -> -0.19); Gauss-Newton x0.84, x0.91.
- [x] Sampler: stretch move kept (DEMove correct but not faster here).

Configs: `configs/forecasts/`.

## 2. Mocks from simulations

Recover the true cosmology (Delta2_star, n_star), and where the truth is
available the IGM histories, with DR1+hires covariances.

Minimizer done for all five (2026-12-08, smoothed mocks; Nyx and ACCEL2 with
the cosmic-variance covariance, `scripts/validation/cosmic_variance/README.md`,
`$SCRATCH/mocks_ff_cv`). n_star shift DR1 / DR1+hires; Delta2_star within 0.42 sigma:

- [ ] mpg_central: -0.40 / -0.49 sigma. Chains pending.
- [ ] mpg_seed: +0.14 / +0.05 sigma. Chains pending.
- [ ] nyx_central: -1.23 / -0.39 sigma. Seeds differ by 1.9 sigma on DR1
  (problems #13, #14, #16).
- [ ] nyx_seed: +0.69 / +0.68 sigma. Same as nyx_central.
- [ ] accel2: +0.43 / +0.22 sigma. Chains pending.

Configs: `configs/mocks/<sim>/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp.yaml`
(`data_sampler.py` picks the synthetic defaults from the mock labels).

## 3. Baseline fit to the data (blinded)

- [x] `forest_mpg_gp` sampler run: `DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1`
  (job 62776413). Best-fit chi2 792.5.
- [x] Check the baseline chi2 (2026-12-08, square amplitudes,
  `$SCRATCH/quadratic_amplitudes/sq/.../chain_1`, `scripts/data/chi2_breakdown.py`):
  chi2 791.70 for 802 points and 53 parameters (749 dof), PTE 0.14;
  DESI 678.8 (681 points), hires 112.9 (121 points). No redshift block has a
  PTE below 0.01; the lowest are DESI z = 3.6 (0.03) and hires z = 3.0 and
  3.4 (0.04-0.05). No misfit at high k: the hires residuals in the last band
  (k 0.05-0.07 s/km) average +0.08 sigma. The DESI residuals are
  +0.6-0.8 diagonal sigma at every k < 0.035 s/km. The full covariance,
  correlated across redshift, makes that cheap: its leading eigenmodes have
  pulls below 1.2.
- [ ] Launch the production sampler with square amplitudes and the new
  walker initialization.
- [ ] Converge the chain: chain_1 reached only 10.5 autocorrelation times
  (target 50); the slowest parameters are the HCD log amplitudes (`HCD_damp4_1`).

Open issues found in chain_1:
- n_star hits the training hull of the emulator in n_p (training range
  [-2.348, -2.252] plus a 5% margin); 25.8% of proposals fall outside the hull.
  Options: validate extrapolation in n_p (leave-extreme-sims-out, emulator
  behaviour below the edge), a per-parameter hull margin, or more training sims.
- `As` touches its upper prior bound (high Delta2_star tail).
- The resolution nuisance is significantly non-zero (`R_coeff` about 0.02, 6 sigma
  at z = 3): understand it.
- HCD amplitudes: linear parametrization + analytic marginalization being
  validated in `scripts/validation/hcd_analytic_marg/` (stage 0 exact; minimizer and
  chain comparison pending). Decide the baseline HCD treatment from it.

## 4. Robustness: variations

At least the DR1 set (`configs/cm2026/variations/`): data (`DESIY1_FFT3_dir`,
`DESIY1_QMLE`, `zmin`, `zmax`, `data_syst_diag`, `bias_eBOSS`), emulator
(`nyx`, `no_emu_cov`, `emu_diag`, `emu_block`, `infl_emu_cov`, `no_inflate`),
cosmology (`cosmo`, `cosmo_74`, `cosmo_mnu_varh`, `cosmo_low_3sig`,
`cosmo_high_3sig`), IGM (`more_igm`, `IGM_priors`), contaminants (`HCD0`,
`HCD_BOSS`, `HCD_linear`, `DLAs`, `LLS_nz4`, `metal_thin`, `metal_deco`,
`metal_si2`, `metal_trad`, `Metals_Ma2025`). Hires-specific additions: kmax of
the high-resolution data, hires alone vs DESI alone, resolution nuisance on/off
and its node count.

- [x] Variations on top of the hires baseline: `base_config` in a YAML
  (`Args.from_yaml`); the set is `configs/hires/variations/`
  (`scripts/configs/generate_hires_variations.py`). The
  resolution-node-count variation is left out for now.
- [ ] Run all variations (minimizer, then sampler).

## 5. Unblinding criteria

- [ ] Check that Delta2_star and n_star do not move much for the variations that
  should not move them (compare shifts with the expected statistical scatter,
  as in CM2026). Investigate any that do.
- [ ] Unblind.

## 6. Comparisons

- [ ] Planck (and Planck + ACT/SPT) predictions for Delta2_star, n_star.
- [ ] Literature: SDSS/BOSS/eBOSS P1D, high-resolution-only analyses.
- [ ] DESI DR1 P1D (CM2026): `PosteriorPlotter` `star_literature`, `reference`.

## 7. Combination with external data

Importance sampling of external chains (Planck, DESI BAO, ...) with the P1D
constraint (`cup1d/postprocessing/importance_sampling.py`,
`scripts/importance/`), as for DR1:

- [ ] sum of neutrino masses (`mnu`)
- [ ] running of the spectral index (`nrun`)
- [ ] effective number of relativistic species (`Neff`)

## Side studies (not blocking)

- [ ] Emulator error: ForestFlow GP predictive error across parameter space vs
  the leave-one-out (l1O) error used in the covariance. If position-dependent
  errors are added to the likelihood, `include_logdet` must be on and the
  covariance recomputed per point.
- [ ] Analytic marginalization of the resolution nuisance (`R_coeff`, 11
  parameters; needs the linear form or linearization of the exponential correction).
