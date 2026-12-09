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
- Running: the bias with a realistic truth. Noiseless forecasts with the DR1
  best-fit metals and HCD as truth, full model, square amplitudes, DR1 and
  DR1 + hires (`configs/forecasts/run_hcd_dr1cont_chain.sh`, outputs
  `$SCRATCH/forecasts_hcdtest/sq_dr1cont_*`): minimizers recover the truth;
  debug chains (array 62917387) running; then production (30000 steps, ask
  first). The verdict needs production: the drift appeared after ~10000 steps.
- Then decide: shift < ~0.3 sigma: keep the model and report the null-truth
  shift as a prior-volume effect. Otherwise: physical priors per HCD class, a
  column-density-distribution model tying the classes, or an ITEM-like choice
  of prior bounds tested on mocks (arXiv:2405.00261); compare square and log
  amplitudes on the same truth by importance reweighting.
- Then sampler mixing: the stretch move has tau ~1500 steps for all 53
  parameters (acceptance 0.05-0.07); compare emcee DE moves with the stretch move.

## Forecasts (roadmap step 1)

- ForestFlow, DR1 and DR1 + hires: 30000 steps done (job 62898471), not
  converged (see above).
- lace_mpg, DR1 (`DESIY1_QMLE3_mpgcen_lace_mpg_sq`): production cancelled (job 62911140) until the n_star bias is solved.

## Mocks (roadmap step 2)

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

- Option to apply the DR1 variations on top of the hires baseline, then run
  them.

## Side studies

- GP predictive variance vs leave-one-out error (`remaining_tests.md`). The
  measured l1O errors are in ForestFlow
  `data/covariance/l1O_cov_forest_mpg_gp.npy`. The 31 l1O GPs may exist on
  the laptop: copy them to ForestFlow `data/gp_emulators/l1O_<sim>.pkl` here
  after checking their ALPHA matches forest_mpg_gp (1e-4); otherwise retrain
  (problem #4).
