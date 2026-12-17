# Next steps

Work to do next for the DESI DR1 + hires paper, in order: runs, checks,
convergence. It is not a list of bugs (`problems.md`) or of agreed side
studies (`remaining_tests.md`); the overall plan is `roadmap_dr1_hires.md`.
Delete an item once done (record the result in the roadmap). Only the plan-status
page in `docs/reports/` lists the next steps and open problems.

## Mocks (roadmap step 2)

- **Nyx IC correction on the model side** (2026-12-15; 256 walkers, up to 100k steps, ~9 min of sampling on a GPU;
  then update the "Nyx IC Correction" artifact). The mocks themselves are never corrected; the model correction is `ic_correction: true`
  (`*_dr1cont_icmodel.yaml`). Five chains, each job runs the minimizer, then emcee, on one GPU (2 h shared; resubmit
  the `chain_N` folder to continue):

  | mock | model IC correction | configuration |
  |---|---|---|
  | nyx_central | yes | `configs/mocks/nyx_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont_icmodel.yaml` |
  | nyx_seed | yes | `configs/mocks/nyx_seed/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont_icmodel.yaml` |
  | nyx_3 | yes | `configs/mocks/nyx_3/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont_icmodel.yaml` |
  | nyx_3 | no | `configs/mocks/nyx_3/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml` |
  | nyx_3_ic (two-fluid run of nyx_3) | no | `configs/mocks/nyx_3_ic/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml` |

  ```bash
  cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d
  for box in nyx_central nyx_seed nyx_3; do sbatch scripts/data/launch_sampler_gpu.sh configs/mocks/$box/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont_icmodel.yaml; done
  for box in nyx_3 nyx_3_ic; do sbatch scripts/data/launch_sampler_gpu.sh configs/mocks/$box/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml; done
  ```

  Outputs: `$SCRATCH/out_DESI_DR1/mock_<box>_dr1cont[_icmodel]/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_N`.
  nyx_central and nyx_seed without the model correction: the production chains
  `$SCRATCH/minimizer_lsq/all/nyx_central_results` and `nyx_seed_true_igm` (`scripts/validation/minimizer_lsq/chains_*.txt`).
  (`configs/mocks/nyx_3_noic` is the same setup as the nyx_3 row without correction: not needed.)
- **Emulator-covariance scaling of mocks, lya against spline** (2026-12-16): mocks and forecasts scale the
  relative emulator covariance by the Lyman-alpha-only P1D (`emu_cov_p1d: lya`, before contaminants,
  resolution and noise); the data keep the spline of the measurement. Test whether the data procedure
  (`emu_cov_p1d: spline`: spline of the noisy, contaminated mock over the whole uncut range of the measurement,
  synthetic P1D and conditional noise outside the kept scales) gives the same posterior. Both configs have the
  same kept data vector (mpg_central dr1cont, seed 1, covariance scaled to the signal), two GPU chains:

  ```bash
  cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d
  for m in lya spline; do sbatch scripts/data/launch_sampler_gpu.sh configs/mocks/mpg_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont_noise_$m.yaml; done
  ```

  Outputs `$SCRATCH/out_DESI_DR1/mock_mpg_central_dr1cont_noise_{lya,spline}/.../chain_N`. Compare
  Delta2_star, n_star (shift in sigma) and the widths. If they differ, decide whether the data should
  move to a Lyman-alpha-only scale (reference model with contaminants and resolution off).
- **Rerun mock validations with the signal-scaled covariance** (2026-12-16): `mock_cov_scaling: signal` is
  now the default; mpg_central errors are up to 20% (DESI) and 24% (HIRES) larger at z = 4 than with the DR1
  covariance, Nyx up to 8% / 21%. Earlier mock chains used the DR1 covariance: rerun the ones we quote
  (mpg_central, nyx_central, the IC tests) before comparing them with new results.
- **Mock noise without the systematic part** (2026-12-16, to change later, not now): `add_noise` draws one
  realization of the full covariance, statistical plus systematic. In the data the systematic part is a
  coherent bias, not a random draw. Draw the noise from the statistical covariance only (and, optionally,
  add one coherent systematic shift as a separate test).
- **Mocks with contaminants or resolution outside the model** (2026-12-16): mocks carry exactly the model's
  contaminant and resolution forms (dr1cont truth, `R_coeff = 0`), so they cannot detect a wrong model, the
  main risk for the data. Build mocks with other forms (e.g. other HCD templates, SiII/SiIII shapes, a DESI
  resolution error from `E_RESOLUTION`) and check the cosmology shift.
- **Estimator window of the P1D bins** (2026-12-16): mocks and model both average over top-hat bins; the
  QMLE/FFT response of the real measurement is in neither. Check whether DESI and HIRES provide a window and
  how much it changes the model at the bin scale.
- **HIRES bin edges** (2026-12-16): `data_Karacayli2022` puts the edges halfway (linearly) between
  log-spaced k (ratio 1.26) and makes the last bin symmetric. Use the paper's bins (log edges, or the
  published ones) and measure the change of the model and chi2.
- **HCD of DESI and HIRES** (2026-12-16): both share the HCD (and metal) parameters, which assumes the same
  DLA masking (catalogue masking for DESI, visual for HIRES). Check how Karacayli+2022 masked them; test
  separate HCD amplitudes for HIRES.
- **Per-data-set resolution models** (2026-12-16): `R_coeff` now applies by default to the DESI data sets
  only (`syst_data_labels: null`). Later: one resolution model per data set (own parameters).
- **Production chains from the least-squares minima: done** (jobs 62978179_0-9, 62978436_0-1, 70k steps, steps/tau
  11-13; figures `scripts/validation/mock_recovery/plot_mock_recovery.py`, Mock table report). 11 of 12 within 1.2 sigma
  (nyx_central -0.93 sigma against -2.06 for its minimizer). ACCEL2 l320_r50 (+2.0 / -1.1 sigma, posterior cut by the
  upper As prior bound) is kept on record but dropped from validation (decision 2026-12-11).
- **Why some MPG/Nyx boxes fail** (2026-12-10, `scripts/validation/mock_failures/`): emulator-exact mocks recover
  Delta2_star within 0.7 sigma (lessons_learned); the production chains decide the rest. Delta2_star profiles and
  DR1-only fits: not needed (decision 2026-12-10).


DR1-contaminant mocks (`scripts/validation/mocks_dr1cont/`), DR1 + hires, forest_mpg_gp; shifts in
the forecast posterior σ (σ(Δ²★) 0.0428, σ(n★) 0.0390). **No IC correction from 2026-12-10**
(`mock_ic_correction: null` by default; results below marked IC-corrected used `nyx_team`), single boxes carry their cosmic
variance, IGM truths fitted on DR1 + hires at the simulation's cosmology (`$SCRATCH/igm_truth_ictc`),
minimizers in `$SCRATCH/mocks_dr1cont_ictc`.

- mpg_central, mpg_seed production chains done (30.5k steps, steps/tau 10-11): posterior mean +0.27 / +0.11 sigma
  and +0.53 / -0.00 sigma; figure `scripts/validation/mock_recovery/plot_mock_recovery.py` ($SCRATCH/mock_recovery).
- Forecasts with the cosmic variance of a single box and the emulator error doubled: done (lessons_learned). Rerun
  `scripts/validation/mock_recovery/plot_mock_recovery.py` as the production chains finish.
- **Emulator resolution correction** (2026-12-10, `scripts/validation/resolution_correction/`):
  fitted on ACCEL2 r50/r25, it makes nyx_central worse (χ² ×2-10), so it is not adopted
  (`emu_resolution_correction: null`). Nothing more to run unless the SPH mocks below show a
  resolution signal.
- **Mocks from other simulations** (2026-12-10), to test the emulator without the Nyx-specific
  issues (recorded IGM outside the MPG training hull, resolution, code):
  - Sherwood: done 2026-12-10 (`configs/mocks/sherwood/`): baseline Δ²★ −2.17σ, n★ +0.09σ; with
    the contaminants fixed −1.36σ. Production chain running (62978179).
  - ACCEL2 l320_r50 (52 kpc/h, close to the MPG 59 kpc/h by box / particles, and the largest box
    at that resolution): needs no resolution correction in principle. The frontier grid has only
    P1D (`/global/cfs/cdirs/desicollab/users/jjchaves/p1d/accel2/frontier_grid/`), so the IGM
    truth must be fitted. Frontier minimizers done 2026-12-10 (no IC, no CV covariance): l160_r25 +1.34/+1.11σ,
    l160_r50 +2.26/−1.20σ, l320_r50 +1.74/−0.78σ. The 100 kpc/h boxes (l320_r100, l640_r100) are dropped:
    χ² 288–380 and n★ at the n_s prior edge, resolution too coarse.
- **What the single-box Δ²★ misses may be** (2026-12-10; resolution ruled out, see lessons_learned):
  1. Box-to-box scatter missing from the covariance: nyx_central and nyx_seed (same cosmology and IGM,
     other seed) differ by 1.8σ in Δ²★ (−2.02 vs −0.19), while the Gaussian CV covariance barely widens
     σ(Δ²★) (debug forecasts: 0.0399 / 0.0420 at ×1 / ×4 against 0.0428). The coherent, box-wide component
     of the cosmic-variance README (nonlinear response to the box modes, tau rescaling) is the suspect.
     Size it: a rank-one amplitude term per box, or the scatter of Δ²★ over more boxes (other Sherwood boxes,
     e.g. 80-2048; more seeds).
  2. Box size: MPG training boxes (45 Mpc/h) have +3-5% low-k power relative to Nyx (80 Mpc/h); not for Sherwood.
- Old production chains of the uncontaminated mocks (`configs/mocks/run_mock_chains.sh`, jobs
  62898961, 62899329, 62899708, partial 62900574) are superseded by the DR1-contaminant mocks;
  kept for reference only.

## Baseline fit (roadmap step 3)

- New minimization with the current baseline (`configs/hires/hires_forestflow.yaml`:
  square amplitudes, extended hull): chi2 791.70,
  `$SCRATCH/baseline_20261208/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1`.
  Debug chain (job 62899239) clean. Hull decided: the extended hull holding
  the 3-sigma (As, ns) region (`hull_extend` n_p +-0.08, Delta2_p x(1+-0.2),
  `hull_reject: true`); 34% of the proposals fall outside it and are
  rejected, so every chain point is inside. chi2 check done (PTE 0.14).
- Contaminant redshift nodes: try one node (a single amplitude per
  contaminant parameter, constant in z) instead of two, fitted to the data
  (minimizer, compare chi2 with the 2-node baseline): only the real data
  say whether one node is good enough. Fewer free amplitudes may also stop
  them absorbing emulator/simulation mismatch, as in the single-box mocks
  (2026-12-09).
- Production chain once the realistic-contaminant forecasts confirm the setup.

## Variations (roadmap step 4)

- DR1 + hires ForestFlow variations written (35 files in
  `configs/hires/variations/`, `scripts/configs/generate_hires_variations.py`,
  each `base_config: ../hires_forestflow.yaml` plus its change): the DR1 set
  adapted to the joint data, `emu_lace_mpg`, `amps_log`, and the hires-specific
  `DESI_only`, `hires_only`, `no_resolution`, `hires_kmax005`. The
  resolution-node-count variation is left out for now (decided 2026-12-09).
- Run them (minimizer, then sampler) after the baseline production chain.
