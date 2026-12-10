# Next steps

Work to do next for the DESI DR1 + hires paper, in order: runs, checks,
convergence. It is not a list of bugs (`problems.md`) or of agreed side
studies (`remaining_tests.md`); the overall plan is `roadmap_dr1_hires.md`.
Delete an item once done (record the result in the roadmap). Each results
page in `docs/reports/` lists the next steps and open problems of its date.

## Mocks (roadmap step 2)

DR1-contaminant mocks (`scripts/validation/mocks_dr1cont/`), DR1 + hires, forest_mpg_gp; shifts in
the forecast posterior σ (σ(Δ²★) 0.0428, σ(n★) 0.0390). Nyx and ACCEL2 mocks are multiplied by
the Nyx team's IC correction C (`mock_ic_correction: nyx_team`), single boxes carry their cosmic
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
  - Sherwood (`Sherwood_2048_40` in the Nyx archive: P-Gadget3 SPH like MP-Gadget, 40 Mpc/h,
    2048^3): mock, IGM truth, minimizer.
  - ACCEL2 l320_r50 (52 kpc/h, close to the MPG 59 kpc/h by box / particles, and the largest box
    at that resolution): needs no resolution correction in principle. The frontier grid has only
    P1D (`/global/cfs/cdirs/desicollab/users/jjchaves/p1d/accel2/frontier_grid/`), so the IGM
    truth must be fitted; single-fluid IC, so the IC correction stays on.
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
