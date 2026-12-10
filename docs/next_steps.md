# Next steps

Work to do next for the DESI DR1 + hires paper, in order: runs, checks,
convergence. It is not a list of bugs (`problems.md`) or of agreed side
studies (`remaining_tests.md`); the overall plan is `roadmap_dr1_hires.md`.
Delete an item once done (record the result in the roadmap). Each results
page in `docs/reports/` lists the next steps and open problems of its date.

## Mocks (roadmap step 2)

DR1-contaminant mocks (`scripts/validation/mocks_dr1cont/`), DR1 + hires, forest_mpg_gp; shifts in
the forecast posterior σ (σ(Δ²★) 0.0428, σ(n★) 0.0390). **No IC correction from 2026-12-10**
(`mock_ic_correction: null` by default; results below marked IC-corrected used `nyx_team`), single boxes carry their cosmic
variance, IGM truths fitted on DR1 + hires at the simulation's cosmology (`$SCRATCH/igm_truth_ictc`),
minimizers in `$SCRATCH/mocks_dr1cont_ictc`.

- mpg_central, mpg_seed: minimizers and debug chains pass (n★ within 0.1σ). Next: production
  chains (`run_chains.sh --array=0-1`), once approved.
- Single boxes, IC-corrected minimizers (2026-12-10): nyx_seed passes (−0.19, −0.01σ; Δχ² 0.15
  for fixing the cosmology), accel2 within ~1σ (+0.95, +0.84; Δχ² 2.3), nyx_central fails
  (−2.02, +0.48; Δχ² 6.65), but passes with the contaminants fixed at the truth (−0.21, −0.49;
  χ² 20.5 vs 4.6): its contaminants absorb the emulator-mock mismatch. Debug chain of nyx_central
  done (job 62938433). Next: find which contaminant parameters take the mismatch (free them one
  family at a time), and whether the one-node contaminant model avoids it. Next: chains of
  nyx_seed and accel2 from the IC-corrected minimizers (debug first), once approved.
- **Forecasts with the cosmic variance of a single box** (2026-12-10): DR1 + hires forecast with
  nyx_central's cosmic-variance covariance ×1 and ×4 (`scripts/validation/cosmic_variance/forecast_cv/`,
  debug chains job 62951142), and with the emulator σ doubled (production chain job 62951366,
  no cosmic variance). Next: check the debug chains, then their production chains; compare
  σ(Δ²★), σ(n★) with the forecast and re-express the single-box shifts.
- **Emulator resolution correction** (2026-12-10, `scripts/validation/resolution_correction/`):
  fitted on ACCEL2 r50/r25, it makes nyx_central worse (χ² ×2-10), so it is not adopted
  (`emu_resolution_correction: null`). Nothing more to run unless the SPH mocks below show a
  resolution signal.
- **Mocks from other simulations** (2026-12-10), to test the emulator without the Nyx-specific
  issues (recorded IGM outside the MPG training hull, resolution, code):
  - Sherwood: done 2026-12-10 (`configs/mocks/sherwood/`): baseline Δ²★ −2.17σ, n★ +0.09σ; with
    the contaminants fixed −1.36σ. Next: check whether Sherwood's initial conditions are single- or
    two-fluid (no IC correction applied), and its box size (40 Mpc/h) effect.
  - ACCEL2 l320_r50 (52 kpc/h, close to the MPG 59 kpc/h by box / particles, and the largest box
    at that resolution): needs no resolution correction in principle. The frontier grid has only
    P1D (`/global/cfs/cdirs/desicollab/users/jjchaves/p1d/accel2/frontier_grid/`), so the IGM
    truth must be fitted. Frontier minimizers done 2026-12-10 (no IC, no CV covariance): l160_r25 +1.34/+1.11σ,
    l160_r50 +2.26/−1.20σ, l320_r50 +1.74/−0.78σ. The 100 kpc/h boxes (l320_r100, l640_r100) are dropped:
    χ² 288–380 and n★ at the n_s prior edge, resolution too coarse.
- **Redo without the IC correction** (2026-12-10 decision): the Nyx/ACCEL2 cosmic-variance
  covariances (`cv_covariance_v3_dr1cont`, computed on IC-corrected mocks), then the single-box
  minimizers (nyx_central, nyx_seed, Nyx grid, CGAN, accel2). The IGM truths (`igm_truth_ictc`)
  and start points are kept. Submitted 2026-12-10 to `$SCRATCH/mocks_v3` (debug jobs 62964265 CV,
  62964266 minimizers; nyx_central/nyx_seed debug chains 62964267 after them); mpg_central/mpg_seed
  production chains 62964264.
- **What the single-box Δ²★ misses may be** (2026-12-10; resolution ruled out, see lessons_learned):
  1. Box-to-box scatter missing from the covariance: nyx_central and nyx_seed (same cosmology and IGM,
     other seed) differ by 1.8σ in Δ²★ (−2.02 vs −0.19), while the Gaussian CV covariance barely widens
     σ(Δ²★) (debug forecasts: 0.0399 / 0.0420 at ×1 / ×4 against 0.0428). The coherent, box-wide component
     of the cosmic-variance README (nonlinear response to the box modes, tau rescaling) is the suspect.
     Size it: a rank-one amplitude term per box, or the scatter of Δ²★ over more boxes (other Sherwood boxes,
     e.g. 80-2048; more seeds).
  2. Contaminant degeneracy (the lead, 2026-12-10: nyx_central misses only with the DR1 contaminants injected,
     both emulators pay Δχ² ≈ 14 at the truth): free the families one at a time; profile χ² in Δ²★ for
     forest_mpg_gp and lace_mpg on the DR1-only production mock.
  3. Box size: MPG training boxes (45 Mpc/h) have +3-5% low-k power relative to Nyx (80 Mpc/h); not for Sherwood.
- **Minimizer results on mocks scatter by ~1σ** (2026-12-10, nyx_central: six starts −0.71 to −0.95σ,
  earlier run −1.67σ, all within Δχ² 1.2). Read mock shifts from chains or a Δ²★ profile, not one
  minimizer run.
- **forest_mpg_gp beyond k ≈ 4/Mpc** (2026-12-10): 2–6% below the MPG simulations, inside the hires
  range (mpg_18 +1.7σ with hires, 0 without). Retune the Arinyo fits / emulator to smaller scales, or
  cut the hires data near 4/Mpc. The IGM parameters (pressure, thermal broadening) do not absorb it: the
  hope was that they would.
- **IGM truth of the MPG hypercube mocks**: χ² at the truth 160–470 (mpg_central 12) while the minimum
  reaches 1–3; check whether the 4-node IGM truth matches the snapshot IGM.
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
