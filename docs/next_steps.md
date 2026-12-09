# Next steps

Work to do next for the DESI DR1 + hires paper, in order: runs, checks,
convergence. It is not a list of bugs (`problems.md`) or of agreed side
studies (`remaining_tests.md`); the overall plan is `roadmap_dr1_hires.md`.
Delete an item once done (record the result in the roadmap). Each results
page in `docs/reports/` lists the next steps and open problems of its date.

## n_star bias from the HCD boundary (absolute priority; blocks every chain)

- Null-truth long chains are biased high in n_star by 1.4-1.8 sigma, driven by
  the 8 HCD amplitudes at their A >= 0 boundary (`lessons_learned.md`,
  2026-12-09). Dropping HCD classes is ruled out (same file).
- The bias with a realistic truth (DR1 best-fit metals and HCD, full model,
  square amplitudes; `configs/forecasts/run_hcd_dr1cont_chain.sh`, outputs
  `$SCRATCH/forecasts_hcdtest/sq_dr1cont_*`): predicted +0.76 sigma (DR1) and
  +0.25 sigma (DR1 + hires) by `predict_shift.py`; debug chains (job 62917387)
  at +0.2-0.3 sigma, not converged. Production (30000 steps, job 62917962,
  launched 2026-12-09) running; then compare with the prediction (+0.25 /
  +0.76 sigma; it depends on the true amplitudes: 0 to +0.8 sigma for x2 to
  x0.5 of the DR1 values in DR1 + hires).
- Forecast with the DR1 + hires baseline best-fit contaminants as truth
  (`make_basecont_config.py`, `..._sq_basecont.yaml`, outputs
  `$SCRATCH/forecasts_hcdtest/sq_basecont_*`): minimizer recovers the truth,
  predicted shift +0.12 sigma (square); debug chain (job 62918100, 4000
  steps, acceptance 0.14): n_star -0.06 to +0.06 sigma along the chain, not
  converged. Production (30000 steps, job 62918674_2, launched 2026-12-09)
  queued; then compare with the prediction.
- Then decide: shift < ~0.3 sigma: keep the model and report the null-truth
  shift as a prior-volume effect. Otherwise: physical priors per HCD class, a
  column-density-distribution model tying the classes, or an ITEM-like choice
  of prior bounds tested on mocks (arXiv:2405.00261).
- `predict_shift.py` on data: extend to log (exp) amplitudes and to
  amplitudes at s = 0 (derivatives directly in A); validate on the real DR1
  log chain (median 0.6 sigma below its best fit); then run it on every fit.
- Then sampler mixing: the stretch move has tau ~1500 steps for all 53
  parameters (acceptance 0.05-0.07); compare emcee DE moves with the stretch move.

## Forecasts (roadmap step 1)

- ForestFlow, DR1 and DR1 + hires: 30000 steps done (job 62898471), not
  converged (see above).
- lace_mpg, DR1 (`DESIY1_QMLE3_mpgcen_lace_mpg_sq`): production cancelled (job 62911140) until the n_star bias is solved.

## Mocks (roadmap step 2)

- All mock chains so far used null contaminants (HCD and metal amplitudes
  at 0): biased by the prior-volume effect, to be recomputed. Rebuild the
  mocks with the DR1 + hires best-fit contaminants (as
  `make_basecont_config.py` does for the forecast), then minimizers and chains.

DR1 + hires, forest_mpg_gp, `configs/mocks/run_mock_chains.sh`:
- mpg_central, mpg_seed, nyx_central: 30000 steps done (jobs 62898961,
  62899329, 62899708), not converged. nyx_seed: production cancelled after it started (job 62900574; partial chain).
- accel2: the mock had only 4 redshifts (loader bug, fixed 2026-12-09, see
  `lessons_learned.md`). Redo IGM truth, 4000-realization covariance and
  refit (running on a login node, log `$SCRATCH/accel2_redo_20261209.log`),
  then a debug chain, then production. The old outputs are `*.4z_invalid`.
- Ask for the run parameters of nyx_seed and nyx_central (problem #16).

## Baseline fit (roadmap step 3)

- New minimization with the current baseline (`configs/hires/hires_forestflow.yaml`:
  square amplitudes, extended hull): chi2 791.70,
  `$SCRATCH/baseline_20261208/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1`.
  Debug chain (job 62899239) clean, but 34% of the points are outside the
  training hull. Production waits for the sampler choice and a decision on
  the hull.
- chi2 check done (PTE 0.14, roadmap step 3). Follow-up: the DESI residuals
  are +0.7 diagonal sigma at all k, allowed by the redshift-correlated
  covariance. Check which covariance component allows it (systematics?)
  before unblinding.

## Variations (roadmap step 4)

- DR1 + hires ForestFlow variations written (35 files in
  `configs/hires/variations/`, `scripts/configs/generate_hires_variations.py`,
  each `base_config: ../hires_forestflow.yaml` plus its change): the DR1 set
  adapted to the joint data, `emu_lace_mpg`, `amps_log`, and the hires-specific
  `DESI_only`, `hires_only`, `no_resolution`, `hires_kmax005`. The
  resolution-node-count variation is left out for now (decided 2026-12-09).
  Then run them
  (minimizer, then sampler), after the n_star bias decision.

## Tooling

- Chain products (`data_sampler.py --stage sample/plot`): add the best-fit
  P1D of the highest-lnP chain sample (now made by hand from
  `MinimizerPlotter` with `fitter.mle_cube` set to that sample).

## Side studies

- GP predictive variance vs leave-one-out error (`remaining_tests.md`): the
  31 l1O GPs are now in ForestFlow `data/gp_emulators/l1O_<sim>.pkl` and the
  measured l1O errors in `data/covariance/l1O_cov_forest_mpg_gp.npy`; run the
  comparison (the cINN l1O bundles are not needed for now).
