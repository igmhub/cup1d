# Next steps

Work to do next for the DESI DR1 + hires paper, in order: runs, checks,
convergence. It is not a list of bugs (`problems.md`) or of agreed side
studies (`remaining_tests.md`); the overall plan is `roadmap_dr1_hires.md`.
Delete an item once done (record the result in the roadmap). Each results
page in `docs/reports/` lists the next steps and open problems of its date.

## Mocks (roadmap step 2)


- **Single-fluid initial conditions of Nyx and ACCEL2** (2026-12-09): the mocks are now
  multiplied by the Nyx team's C (two-fluid / single-fluid at fixed IGM, 2-4.5% lower;
  `mock_ic_correction: nyx_team`, `scripts/validation/nyx_ic_correction/`). Every earlier Nyx and
  ACCEL2 result (IGM truths, minimizers, debug chains, the native-ratio test truths in
  `$SCRATCH/igm_truth_ic`) used uncorrected or wrongly corrected mocks: refit the IGM truth of
  nyx_central (then nyx_seed and accel2) at the recorded mean flux, then free, and rerun their
  minimizers from it.
- DR1-contaminant mocks (`scripts/validation/mocks_dr1cont/`), shifts in the
  forecast posterior sigma (DR1 + hires, DR1 truth: sigma(Delta2_star) 0.0428,
  sigma(n_star) 0.0390; IGM per z in
  `$SCRATCH/mocks_dr1cont_check/forecast_igm_sigma.npz`):
  - mpg_central, mpg_seed: minimizers and debug chains pass (n_star within
    0.1 sigma). Next: production chains (`run_chains.sh --array=0-1`).
  - Single boxes refitted from IGM truths fitted on DR1 + hires at the
    simulation's cosmology (4 nodes enough: chi2 flat beyond 3-4 nodes on
    nyx_central), `$SCRATCH/mocks_dr1cont_simtruth`: nyx_seed passes
    (-0.24, +0.08 sigma; debug chain job 62929065); nyx_central fails
    (Delta2_star -1.43, n_star +0.86 sigma; IGM and z > 3 HCD absorb it);
    accel2 fails (+1.25, +1.03) with its truth at the edge of the training
    hull (null-mock truth chi2 91). Next: decide how to read nyx_central and
    accel2 (emulator mismatch vs model), e.g. Delta chi2 at fixed cosmology
    from the new truth.

DR1 + hires, forest_mpg_gp, `configs/mocks/run_mock_chains.sh`:
- mpg_central, mpg_seed, nyx_central: 30000 steps done (jobs 62898961,
  62899329, 62899708), not converged. nyx_seed: production cancelled after it started (job 62900574; partial chain).
- accel2: the mock had only 4 redshifts (loader bug, fixed 2026-12-09, see
  `lessons_learned.md`); its corrected inputs are ready and it is rebuilt
  with contaminants like the others. The old outputs are `*.4z_invalid`.

- **Forecasts with the cosmic variance of a single box** (2026-12-09): the forecast σ, used
  to judge mock shifts, ignore that the Nyx and ACCEL2 boxes carry cosmic variance. Run
  forecasts with the cosmic-variance covariance of nyx_central, nyx_seed and accel2 added
  (`$SCRATCH/cv_covariance_v3_dr1cont`), to see how it changes σ(Δ²★) and σ(n★) and the
  shift predicted from the minimizer.
- **Resolution and box size of the training simulations** (2026-12-09): first look with the
  ACCEL2 frontier grid in `scripts/validation/accel2_convergence/` (box: +1–2% per halving,
  smooth; resolution: −10 to −30% at k = 2–5/Mpc and not converged, mixed with mean-flux
  differences). Next: the mean flux of each snapshot, to compare at a common mean flux;
  then decide whether a correction or an extra error term is needed for the LaCE boxes.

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
