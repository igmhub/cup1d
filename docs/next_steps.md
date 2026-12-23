# Next steps

Work to do next for the DESI DR1 + hires paper, in order: runs, checks,
convergence. It is not a list of bugs (`problems.md`) or of agreed side
studies (`remaining_tests.md`); the overall plan is `roadmap_dr1_hires.md`.
Delete an item once done (record the result in the roadmap). Only the plan-status
page in `docs/reports/` lists the next steps and open problems.

## Mocks (roadmap step 2)

- **Emulator improvement plan** (agreed 2026-12-19; one idea at a time, one artifact per idea, always against
  forest_mpg_gp, plus forest_mpg7 = A1 as a second reference; if A or B beats forest_mpg_gp, try A+B):
  - A2 = forest_mpg7a: implemented and evaluated (2026-12-19, lessons_learned): more accurate than forest_mpg_gp, but
    the DR1+hires best fit sits on the kF-kF_filt hull edge (chi2 +6.8 with the common covariance). Decide with the
    user: freeze kF_filt to the fiducial history, a prior keeping kF_filt/kF in the training band, or widen the band.
  - B = forest_mpg7b (6 inputs, linear mean + residual GP, no blend, nugget floor 1e-5) and A2+B = forest_mpg7ab
    (7 inputs, own z_rei, sampled kF_filt): trained 2026-12-19 (transforms one at a time: v1 linear mean only, v2
    + ln tau_eff input, v3 + log(-bias_eta), log(kp) outputs; v3 kept). Evaluated 2026-12-20 (page
    `docs/reports/2026-12-20_emulator_comparison_7ab.html`): 7ab ~ 7a (same extrapolation, second blob +4.6, mpg_reio
    -1.7 sigma), 7b worse (n_star -1 sigma on mpg_central/seed, second blob survives). Neither leaves the hull: the
    7ab DR1 fit is on the kF-kF_filt hull edge like 7a. Production config `configs/hires/hires_forestmpg7ab.yaml`,
    minimizer `global_opt/forest_mpg7ab/chain_1` (chi2 815.21, no errors) and smoke test done; chain only if asked
    (expected to repeat the forest_mpg7a chain). No 7b production chains (user, 2026-12-19).
  - **Minimizer: CMA-ES with evosax** (user, 2026-12-20; problem #29). The cup1d minimizer stops 1-4 above the minimum
    on the hull edge (forest_mpg7a); CMA-ES on the compiled batch likelihood (`scripts/validation/emulator_eval/
    global_min.py`, own implementation) is reproducible to 0.01 in chi2 and lands where the chain is. For the baseline:
    rebuild it on evosax (https://github.com/RobertTLange/evosax; JAX, whole ask/evaluate/tell loop jitted, GPU,
    BIPOP/IPOP restarts, several seeds or models in one call), add it as `minimizer.method: cmaes` (JAX backend),
    check it reproduces the 4-node forest_mpg7a fit (789.97, Delta2_star 0.443) and the hull-edge cases, time it on a
    GPU node. Installing evosax into env `lace` needs the user's OK.
  - Soft hull (penalty for leaving the hull, growing with distance; never a parameter-dependent covariance): a
    separate, independent test, not part of 7b/7ab; open whether needed (extrapolation test: forest_mpg7a error
    0.3% inside, 0.7% at 0.5-1 sd outside).
  - forest_mpg7a to replace forest_mpg_gp (user, 2026-12-20; extrapolation and soft hull parked): DR1+hires chain done
    (page `docs/reports/2026-12-20_chain_forest_mpg7a_dr1hires.html`). Next: mock chains with forest_mpg7a (mpg_central,
    mpg_seed, mpg_reio, nyx_central, nyx_seed, accel2, sherwood) and forest_mpg_gp references where missing (accel2,
    sherwood; nyx ones are from 2026-12-17: check the baseline), DR1-only chain, and an emulator-exact mock. Decide the
    gamma node count (1-2 nodes cost nothing in the minimizer scan) before the mock chains. Then switch the baseline.
  - Checks per variant, from one reusable pipeline (scripts, not ad hoc): P1D accuracy (L1O vs simulation, mpg_seed,
    mpg_reio); derivative smoothness along rays to the forest_mpg7 and forest_mpg_gp DR1+hires posteriors; minimizer
    chi2 for DR1+hires (own and forest_mpg_gp covariance; the latter decides), mpg_central, mpg_seed, mpg_reio. If all
    better: stop and ask; only sampler --test jobs without approval; then mock chains (accuracy and sigma of
    Delta2_star, n_star), then a DR1+hires chain (two blobs?). Delta2_star-n_star figure: add the DR1 ellipsoid fit.
  - C (separate test, later): control variates; first with mpg_central/mpg_seed pairs (cheap model = Arinyo fit or
    an emulator), later possibly cheap low-resolution simulations.
  - Reference: forest_mpg_gp DR1+hires chain on the current baseline (`forest_mpg_gp/chain_4`, done): two lobes remain.
  - Possible later: P1D derivative studies with the Nyx (and Lyssa) suites — are the Delta2_p and mF derivatives
    universal (independent of the IGM), so they could be enforced everywhere? (`derivatives.py` does it for MPG.)
- **nyx_3 and nyx_3_ic miss by 2-3.4 sigma** (2026-12-17), with or without the model IC correction, while
  nyx_central and nyx_seed pass (< 0.75 sigma): not the broken z = 3.6 snapshot (nyx_3_ic has a healthy one).
  nyx_3 has the most distant cosmology (Delta2_star 0.434, n_star -2.249); the LLS amplitudes come out below
  their truth and correlate with n_star. Find why (emulator at that cosmology, hull, contaminant degeneracy).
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
  the default (it changes the errors little: lessons_learned 2026-12-17). Done for the 4 Nyx boxes and
  mpg_central (2026-12-17); still to rerun: mpg_seed, Sherwood, ACCEL2 l160_r25.
- **HIRES bin edges** (2026-12-16): `data_Karacayli2022` puts the edges halfway (linearly) between Asked Naim (draft `docs/reports/2026-12-17_email_naim_draft.md`), with the HIRES statistical covariance,
  the separate systematic components (resolution) and the bin-evaluation offset of both measurements.
  log-spaced k (ratio 1.26) and makes the last bin symmetric. Use the paper's bins (log edges, or the
  published ones) and measure the change of the model and chi2.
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
- Old production chains of the uncontaminated mocks (`configs/mocks/run_mock_chains.sh`, jobs
  62898961, 62899329, 62899708, partial 62900574) are superseded by the DR1-contaminant mocks;
  kept for reference only.

- **DR1 and DR1+hires forest_mpg chains on the 2026-12-18 baseline** (one HCD node, exp_soft floors, log metals, one
  s_Lya_SiII node): jobs 63415450 (`DESIY1_QMLE3/DESI_only/forest_mpg_gp/chain_3`) and 63415452
  (`DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_3`). Aim: do the projection effects shrink with hires?
- **Metal nodes:** decide one node for f_Lya_SiII and/or f_SiIIa_SiIII (minimizers in lessons_learned, 2026-12-18);
  then a DR1 lace_mpg chain on the final baseline, and the mock/forecast truths regenerated from it (the current
  truths, from chain_2, have two s_Lya_SiII nodes: chi2 15 at the truth of the noiseless dr1cont forecast).

## Constraining power: DR1 paper against the new analysis (2026-12-17)

- **DR1 chains with the updated priors: done, not converged** (2026-12-17; lace_mpg steps/tau 26, acceptance 0.03,
  sd 0.041 / 0.030; forest_mpg steps/tau 12, acceptance 0.01, sd 0.062 / 0.041; Data Chains (WIP) page). The HCD
  amplitudes and ns set tau (3600-4700 steps): continue both (resume) if their widths are to be quoted.

## Baseline fit (roadmap step 3)

- **Prior update of the baseline (2026-12-17, `configs/hires/hires_forestflow.yaml` and all variations):** metal
  amplitudes in log A (as DR1); HCD amplitudes with a soft floor, u = ln(A + 1e-3) (otype `exp_soft`, A = 0 allowed,
  log-uniform above the detectable amplitude); IGM priors from the 100th training percentile with the tau
  rescalings (tau_eff +-0.43 instead of +-0.22); hull extended to Delta2_p x(1 +- 0.3) (As 0.96-3.57e-9). Minimizers
  running on the login node (amps_soft, DESI_only_amps_soft, DESI_only_lace_mpg_amps_soft); then the GPU chains
  (needs a go-ahead). Make `amps_soft` the baseline (rename) once the chains look right.
- **Soft-floor A0 sensitivity** (2026-12-17): rerun with A0 = 3e-4 and 3e-3 and check that Delta2_star, n_star move by well
  under 0.3 sigma.


- **Mocks and forecasts with the updated priors:** their configs are standalone (no `base_config`), so they still
  use square amplitudes, the DR1 IGM priors and Delta2_p 0.2. Update them before the next mock or forecast runs.

- New minimization with the current baseline (`configs/hires/hires_forestflow.yaml`:
  square amplitudes, extended hull): chi2 791.70,
  `$SCRATCH/baseline_20261208/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1`.
  Debug chain (job 62899239) clean. Hull decided: the extended hull holding
  the 3-sigma (As, ns) region (`hull_extend` n_p +-0.08, Delta2_p x(1+-0.2),
  `hull_reject: true`); 34% of the proposals fall outside it and are
  rejected, so every chain point is inside. chi2 check done (PTE 0.14).
- Production chain: the DR1+hires data chain of 2026-12-17 (job 63372982, chain_2, steps/tau 65, burn-in
  re-extracted at 1.5 tau of the kept chain) is converged; minimizer chi2 785.39.

- **Hull and IGM priors: decided** (user, 2026-12-23; used first in the recovery test of the pressure emulators): 2D projections of
  ALL the emulator inputs, Delta2_p and n_p included, the same at every redshift, 5% margin, no extension
  (`use_hull: true, hull_extend: null`); IGM priors = the whole training range of each input at every redshift
  (`fid_igm.prior_range: training`), because z is not an emulator input. DR1+hires is expected to press on this hull (only 6% of
  the base3 posterior is inside): accepted for the selection of the emulator, to be revisited for the final analysis.
- **Hull test** (user, 2026-12-22; after the new emulator): the same model with the 2D-projection hull and with the
  full-dimensional hull (`Hull(multi_dim=True)`, needs a YAML option and its JAX version) against the baseline without hull.
  Compare Delta2_star, n_star, widths. As a hard cut the full one would reject nearly all of today's posterior.
- **Checks to repeat with the new emulator** (user, 2026-12-22):
  1. n_p extrapolation: posterior against the same samples reweighted to the un-extended one, DR1 and
     DR1+hires (forest_mpg7a: n_star moves by up to 1 sigma).
  2. Fraction of the posterior below the training n_p range (forest_mpg7a DR1+hires: 84%).
  3. kF_filt nodes against their lower prior edge (forest_mpg7a: 48% of kF_filt_1, z = 2.7, within 3% of it).
  4. sigma(n_star) of the forecast against the data (forest_mpg7a: 1.5 times the data's).
  5. Accuracy at the low n_p the data prefer: the emulator against a simulation there, if the new suite has one.
- **Emulator covariance of the new emulator** (2026-12-22): write its `error_terms_<label>.npz` (ForestFlow
  `scripts/training_emulators/error_terms.py <label>`) before any fit: the baseline needs it.

## Variations (roadmap step 4)

- DR1 + hires ForestFlow variations written (35 files in
  `configs/hires/variations/`, `scripts/configs/generate_hires_variations.py`,
  each `base_config: ../hires_forestflow.yaml` plus its change): the DR1 set
  adapted to the joint data, `emu_lace_mpg`, `amps_log`, and the hires-specific
  `DESI_only`, `hires_only`, `no_resolution`, `hires_kmax005`. The
  resolution-node-count variation is left out for now (decided 2026-12-09).
- Run them (minimizer, then sampler) after the baseline production chain.

## Possible implementations

Ideas kept on record, not planned: decide before moving one to the sections above.

- **Systematic error from the external simulations** (user, 2026-12-22): the seven non-MPG base3 mocks are noiseless
  and scatter by 1.3 sigma (rms) in Delta2_star and 0.8 sigma in n_star. Each simulation has its own problems, so
  their scatter is not directly an error bar. Decide later whether, and how, to quote one.
- **Systematic error from He II reionization timing** (user, 2026-12-23: as a term of the emulator covariance, not as an error on
  Delta2_star and n_star; never both). Fixed covariance, coherent in z and k, with the shape of the mpg_reio emulator error of each
  emulator. mpg_reio is realistic (T0 peak at z = 3.0, as Gaikwad+21 and Villasenor+22; all training boxes at 3.5). It is one
  simulation: with the term, mpg_reio stops being an independent recovery test, so run the recovery without it first.
- **Choice of the pressure emulator** (user, 2026-12-23): no recovery tests on other mocks. Use the emulator that does best on the five
  mocks and whose DR1+hires fit tries to stay inside the priors and the hull. By that rule B (kF + u0) leads by a small margin
  (`scripts/validation/pressure_recovery/README.md`); the user has not decided yet.
- **Relabel the Nyx cosmologies** (n_s applied twice, problem 36) and find out whether cgan and ACCEL2 are affected: did their IC code read
  a transfer function or an already tilted power spectrum? (n_s = 0.96 in both.)
- **Hull in n_p for the final analysis:** with the 5% hull the DR1+hires error of n_star is close to that of the hull alone. Decide what to
  quote, or whether boxes with a wider range of slopes are needed.
- **How the model is evaluated in a P1D bin (DESI QMLE)** (2026-12-17, read in lyspeq commit c670d59,
  `$SCRATCH/external/lyspeq`): the estimator models the signal as S_fid + sum_b theta_b Q_b, with a smooth fiducial
  (PD13 fit or a table; on by default) and top-hat k bands by default (`KBinningMethod` 0; also linear and Hanning),
  redshift bins shared linearly between neighbours by default (`RedshiftBinningMethod` 1). The output is
  PLYA = theta_b + P_fid(k_c, z_c), the fiducial at the bin centre (core/quadratic_estimate.cpp:805, 959); the DR1
  file has the PFID column (and PLYA is post-processed: continuum, SB1). With full inverse-Fisher normalization,
  E[theta_b] is the (Fisher-weighted) bin average of P_true - P_fid, so E[PLYA] = <P_true>_bin + P_fid(k_c, z_c) -
  <P_fid>_bin. cup1d compares with <P_model>_bin (top-hat in k, at z_c): it misses the model-independent offset
  P_fid(k_c, z_c) - <P_fid>_bin (curvature of the smooth fiducial in k and, through the linear z sharing, in z).
  The metal oscillations are in both <P_true> and <P_model>, so the top-hat average already handles them (bin width
  5e-4 s/km against a period ~2.8e-3); they enter only through non-uniform weights inside a bin (second order).
  lyspeq normalizes with the full inverse Fisher matrix (Newton-Raphson), so the band response is the identity.
  To do: get the binning methods and fiducial (asked Naim; not in the file header), compute the offset per bin,
  compare its size with the errors; if relevant, add it to the model (or subtract it from the data).
- **Mocks with contaminants or resolution outside the model** (2026-12-16): mocks carry exactly the model's
  contaminant and resolution forms (dr1cont truth, `R_coeff = 0`), so they cannot detect a wrong model, the
  main risk for the data. Build mocks with other forms (e.g. other HCD templates, SiII/SiIII shapes, a DESI
  resolution error from `E_RESOLUTION`) and check the cosmology shift.
- **Mock noise without the systematic part** (2026-12-16, to change later, not now): `add_noise` draws one
  realization of the full covariance, statistical plus systematic. In the data the systematic part is a
  coherent bias, not a random draw. Draw the noise from the statistical covariance only (and, optionally,
  add one coherent systematic shift as a separate test).
- **Different HCD parameters for DESI and HIRES** (2026-12-16): both share the HCD (and metal) parameters, which assumes the same
  DLA masking (catalogue masking for DESI, visual for HIRES). Check how Karacayli+2022 masked them; test
  separate HCD amplitudes for HIRES.
- **Per-data-set resolution models** (2026-12-16): `R_coeff` now applies by default to the DESI data sets
  only (`syst_data_labels: null`). Later: one resolution model per data set (own parameters).
- **What the single-box Δ²★ misses may be** (2026-12-10; resolution ruled out, see lessons_learned):
  1. Box-to-box scatter missing from the covariance: nyx_central and nyx_seed (same cosmology and IGM,
     other seed) differ by 1.8σ in Δ²★ (−2.02 vs −0.19), while the Gaussian CV covariance barely widens
     σ(Δ²★) (debug forecasts: 0.0399 / 0.0420 at ×1 / ×4 against 0.0428). The coherent, box-wide component
     of the cosmic-variance README (nonlinear response to the box modes, tau rescaling) is the suspect.
     Size it: a rank-one amplitude term per box, or the scatter of Δ²★ over more boxes (other Sherwood boxes,
     e.g. 80-2048; more seeds).
  2. Box size: MPG training boxes (45 Mpc/h) have +3-5% low-k power relative to Nyx (80 Mpc/h); not for Sherwood.
- **Cosmic-variance covariance treats box modes as independent** (problem #16 until 2026-12-17): at k > 1/Mpc
  nyx_seed is coherently 0.3-0.6% above nyx_central at every z and in all 3 axes (7-14 sigma for independent modes);
  likely part of why single boxes miss. Details in `scripts/validation/cosmic_variance`.
- Contaminant redshift nodes: try one node (a single amplitude per
  contaminant parameter, constant in z) instead of two, fitted to the data
  (minimizer, compare chi2 with the 2-node baseline): only the real data
  say whether one node is good enough. Fewer free amplitudes may also stop
  them absorbing emulator/simulation mismatch, as in the single-box mocks
  (2026-12-09).
- **Different numbers of redshift nodes per metal family** (2026-12-17): one node is enough for six metal families
  (chi2 +5.5 for 6 fewer parameters, DR1 + hires), while f_SiIIb_SiIII and s_SiIIa_SiIIb change by 2.5-2.7 sigma
  between the nodes and need two (one node for all metals: chi2 +19.5 for 8 fewer, p 0.012). Hard to justify
  physically (why would only some metals evolve?), so not adopted. Configs
  `configs/hires/variations/amps_soft_metals1_{unconstrained,evolving2,all}.yaml`; numbers in lessons_learned.

- **forest_mpg upper Delta2_star branch** (lessons 2026-12-18): the main mode sits below the training n_p range
  and at a gamma hull wall. Proposed: DR1+hires forest_mpg chain with hull_extend off (GPU, approval) to see the
  posterior without the extended region; Arinyo coefficients derived per sample (plan phase 1).
- **Arinyo direct fit** (`emulator_label: arinyo_direct`, plan `docs/plan_arinyo_direct_fit.md`, lessons_learned 2026-12-18,
  `scripts/validation/arinyo_direct/README.md`): now 4 nodes per coefficient, very wide priors (Arinyo and As, ns), no
  emulator covariance. Minimizer node scans done (DR1 and DR1+hires; kp keeps 4 nodes: fewer moves the cosmology at
  no chi2 cost). Next (user, 2026-12-18): start from the forest_mpg (emulator) best fit projected onto the histories,
  refit to the minimum (`node_scan.py --start <forest minimizer_results.npy>` needs a loader for emulator results, or
  `second_start.py`), then launch the chain from that minimum (GPU, approval; smoke test first). Node set to settle
  between 4/4/4 and 5/4/4 (biases/others/kp), watching Delta2_star, n_star and beta, not only chi2. DR1 alone has
  several minima (653.95, 663.11 at 4/4/4). Rerun the emulator forecast with the chosen nodes; phase 0 still open.
