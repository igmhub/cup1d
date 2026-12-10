# Next steps

Work to do next for the DESI DR1 + hires paper, in order: runs, checks,
convergence. It is not a list of bugs (`problems.md`) or of agreed side
studies (`remaining_tests.md`); the overall plan is `roadmap_dr1_hires.md`.
Delete an item once done (record the result in the roadmap). Each results
page in `docs/reports/` lists the next steps and open problems of its date.

## Mocks (roadmap step 2)

- **Production chains from the least-squares minima** (submitted 2026-12-10, 70k steps,
  `scripts/validation/minimizer_lsq/run_chains_list.sh`): job 62978179_0-9 sherwood, nyx_central, nyx_seed (CV),
  mpg_curved, mpg_growth, mpg_neutrinos, mpg_reio, mpg_running (no CV), nyx_cgan_base, nyx_cgan_val (CV);
  job 62978436_0-1 accel2 l160_r25, l320_r50 (CV, `accel2_convergence/frontier_cv.py`). Chains in the folders of
  `chains_production.txt` / `chains_frontier.txt`. Next: check convergence (steps/tau), posterior-mean shifts, table.
- Emulator-exact mocks done (lessons_learned): Delta2_star within 0.7 sigma from the own-IGM start, so the
  sub-percent emulator-simulation differences move the minimum; whether the chains (with the L1O emulator
  covariance) cover the truth decides if the emulator error budget is too small. Next: production chains of
  mpg_0, mpg_7, mpg_14 (real mocks) once approved.
- **Why some MPG/Nyx boxes fail** (2026-12-10, `scripts/validation/mock_failures/`): emulator-exact mocks recover
  Delta2_star within 0.7 sigma (lessons_learned); the production chains decide the rest. Delta2_star profiles and
  DR1-only fits: not needed (decision 2026-12-10).
- **Least-squares minimizer in cup1d** (2026-12-10): default `minimizer.method: least_squares`, then a Nelder-Mead
  check (`check_nelder_mead`). It stops at the hull wall (`scripts/validation/minimizer_lsq/lsq_restarts.py`: mpg_reio
  from the default start ends at -2lnP 7.68 against the wall, restarts do not move it, Nelder-Mead slides along the
  wall to 5.23; without the wall 3.21, outside the hull). Next: decide how to make the wall smooth for least squares.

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
- **forest_mpg_gp beyond k ≈ 4/Mpc** (2026-12-10): the hires data reach 0.063 s/km (about 4.7-5.4/Mpc). In
  0.04-0.063 s/km the L1O emulator / mock is 0-1% for most MPG boxes (mpg_18 -0.9% and mpg_14 -0.9% at every z,
  mpg_28 -5.5%); beyond the data (> 0.065 s/km) the Arinyo projection is 5-20% low for almost every box. mpg_18:
  +1.7 sigma with hires, 0 without (old Nelder-Mead runs). Next: retune the Arinyo fits to smaller scales before
  raising the hires cut.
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
