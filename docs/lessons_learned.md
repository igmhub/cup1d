# Lessons learned

Short, dated notes on what was tried, what was measured and what was decided,
so that the same questions are not reopened. Newest first.

## 2026-12-23 — Recovery test of the pressure emulators: the hull with cosmology inputs decides n_star, not the data

- 18 chains (A kF + ln(kF_filt/kF), B kF + u0, D kF + ln kF_filt; five mocks, DR1+hires), `scripts/validation/pressure_recovery/README.md`.
- Priors and hull alone (2D projections of all the inputs, 5%), no data: n_star -2.298 +- 0.023; Delta2_star 0.314 +- 0.052 (A, D),
  0.350 +- 0.057 (B). Mock posteriors: about +-0.021 and +-0.038. A good recovery of n_star with this hull says little about the emulator.
- DR1+hires (unblinded for this test, user): best fits on the hull for the three, chi2 832-834 for 757 dof (3%), gamma at low z against its
  limit. B stays farthest from the limits in cosmology; D piles up at the low n_star edge; A gains most if the hull is relaxed (14.4).
- Mocks with the corrected Nyx truth: RMS of the mean in Delta2_star 0.78 (A), 0.51 (B), 0.66 (D) forecast sigma. B leads by little.
- The fraction of samples in the 5% margin is 67% with no data: compare with that, not with zero.
- Always compare a mock posterior with the priors-and-hull-only one (`prior_only.py`) before reading a recovery as a success.
- `interior_minimum.py` (Newton with a logarithmic wall, exact Hessian) finds best fits on the hull where L-BFGS and Nelder-Mead stop.

## 2026-12-22 — Pressure-input campaign: a second pressure input helps; fixp3d targets kept

- Nested leave-one-box-out, kernel chosen from the inner loss (ForestFlow `scripts/training_emulators/pressure_v2/README.md`).
  Held-out P1D error vs fit, k > 3/Mpc: kF 1.77%, kF + kF_filt 1.27%, kF + u0 1.48%; all k 1.07 / 0.96 / 0.94%.
  Only the kF_filt gain at k > 3 is significant; kF_filt and u0 are tied.
- Best candidate on P1D accuracy (nothing selected before the cosmology recovery test): kF + kF_filt as ln(kF_filt/kF), Matern-5/2, constant mean, tuned nugget, `arinyo_fixp3d`. Gain over the
  forest_mpg7a recipe is small: -0.08% vs simulation (95% -0.26 to +0.10).
- Joint-redshift Arinyo targets are not significantly better than fixp3d in any band.
- The inner loss is optimistic by 1.1-2.2 (fixp3d): quote held-out errors only.
- mpg_reio stays at 1.8%: 2.3-2.9% at z = 2.25-3 (2.6-3.9 times the pooled left-out error, coherent in k and z), normal
  from z = 3.5. It is realistic: T0 peaks at z = 3.0 as in Gaikwad+21 and Villasenor+22, all 30 training boxes at z = 3.5.
  chi2 of T0 against Gaikwad+21 (10 points, diagonal): mpg_reio 19.9, next box 32.4, mpg_central 33.3.

## 2026-12-20 — forest_mpg7a DR1+hires chain and redshift-node scan

- Chain (`forest_mpg7a/chain_2`, steps/tau 68): one blob, Delta2_star 0.448 +- 0.033, n_star -2.339 +- 0.024 (blinded;
  forest_mpg_gp chain_4 0.450 +- 0.052 / -2.328 +- 0.027, two lobes). forest_mpg_gp's second lobe runs along low tau_eff
  (r up to -0.75 with Delta2_star); forest_mpg7a removes it. Nuisance shifts > 1 sigma_gp: tau_eff_0 +2.1, sigT_kms_2
  +1.6, tau_eff_2 +1.5, f_Lya_SiIII_0 +1.3, HCD_damp1 -1.2. kF_filt_kms_1 (z 2.7) at its lower prior edge (31%), which is
  already below every training simulation (lowest factor 0.76): the data want less filtering than the suite; r with
  Delta2_star -0.13. At z 2.2-2.8 the posterior kF and kF_filt lie below every training history (inside the 7D hull).
- Node scan (15 minimizers, common forest_mpg_gp covariance, all from the forest_mpg7a IC; baseline 4 nodes everywhere
  chi2 791.64; minimizer precision ~ +-2 because the best fits sit on the hull edge): kF_filt 1/2/6 nodes +5.9/+5.9/-0.5
  (n_star +1.1/+1.9 sigma with 1/2); pressure (kF + kF_filt) 1/2/3/6 +17.5/+14.4/+5.0/+2.5; thermal (sigT, gamma)
  (1,1) +6.2, (2,1) +5.1, (2,2) +4.3, (3,3) +2.0, (4,1) +1.6, (4,2) +1.2, (4,3) +0.7, (6,6) +1.1, cosmology within
  0.2 sigma for sigT 4. Keep 4 nodes for kF, kF_filt, sigT; gamma can drop to 1-2 nodes.
- The starting point matters on the hull edge: the same 4-node fit reaches 791.64 from the forest_mpg7a IC and 793.37
  from the lace_mpg IC (Delta2_star 0.416 against 0.439, 0.7 sigma). Saved the forest_mpg7a IC file.

## 2026-12-20 — forest_mpg7b / forest_mpg7ab: the linear mean buys nothing; the hull edge stays

- Minimizers, DR1+hires with the common forest_mpg_gp covariance (chi2; blinded Delta2_star, n_star): forest_mpg_gp
  786.58 (0.400, -2.314), forest_mpg7a 793.37 (0.439, -2.304, hull edge), forest_mpg7b 794.71 (0.460, -2.324, convex),
  forest_mpg7ab 795.32 (0.452, -2.294, hull edge). Mocks (best fit - truth)/sigma Delta2_star / n_star: mpg_central
  gp +0.51/-0.33, 7a -0.24/-0.35, 7b +0.13/-0.85, 7ab -0.09/-0.27; mpg_seed gp +0.76/-0.45, 7a +0.13/-0.42,
  7b +0.52/-1.01, 7ab +0.26/-0.35; mpg_reio 7a -1.24/-0.04, 7b -1.17/-0.04, 7ab -1.71/-0.14 (gp: no errors).
- Blob profile, second - main: forest_mpg7b +0.34 (blob survives), forest_mpg7ab +4.62 (like 7a +5.24).
- So the 7th input (A2) is what matters; the linear mean + nugget floor (B) changes extrapolation errors by < 0.1%.
  Removing the cut posterior needs the likelihood to leave the hull (soft hull or a widened hull), not a better GP.

## 2026-12-19 — Extrapolation test, blob profile, forest_mpg7a chain: the second blob goes with forest_mpg7a

- Extrapolation (`extrapolation.py`; held-out simulations refitted, error against distance outside the hull of the
  rest, training sd), median rms P1D error k 1-3 / 3-5.5 %: forest_mpg_gp inside 0.51/0.54, 0-0.25 1.24/1.63,
  0.5-1 3.24/3.97 (singles only); forest_mpg7 0.27/0.49, 0.47/0.74, 0.94/1.19; forest_mpg7a 0.29/0.51, 0.37/0.59,
  0.70/1.33. The 7-input GPs extrapolate far better than forest_mpg_gp; a 6-input linear-mean GP (forest_mpg7b
  variants) grows like forest_mpg7, so the linear mean adds little (long length scales already extrapolate
  nearly linearly).
- Blob profile (`blob_profile.py`; 8+8 forest_mpg_gp chain_4 samples, cosmology fixed, rest re-minimized, common
  covariance), min chi2 second blob - main blob: forest_mpg_gp +1.2, forest_mpg7 -0.4 (profile flat in Delta2_star:
  weak constraint), forest_mpg7a +5.2 (+5 to +26 per sample). Plain importance reweighting with frozen nuisances fails
  (Delta chi2 +40-60, weights on one sample): the nuisances must be re-minimized.
- forest_mpg7a DR1+hires chain (`forest_mpg7a/chain_2`, steps/tau 68): one blob, Delta2_star 0.448 +- 0.033, n_star
  -2.339 +- 0.024 (forest_mpg_gp 0.450 +- 0.052 / -2.328 +- 0.027 with two lobes; blinded). But the kF_filt factors
  sit low, node 1 at its prior edge (cube median 0.03): the data want a smaller filtering scale than the simulations
  have; the posterior is partly shaped by that edge.

## 2026-12-19 — GP nugget: floor at 1e-5 (free, it runs to its bound and fits mpg_central's cosmic variance)

With the loss fixed, the nugget of `train_forest_mpg7.py` goes to its 1e-7 bound: the GP reproduces mpg_central
exactly, and the error on mpg_seed (same physics, other seed) rises to 0.5% at k = 6. The seed-to-seed scatter of
the Arinyo targets (0.01 in output sd) cannot set it directly (mostly along directions the P1D ignores). Scan of
fixed nuggets for forest_mpg7a, length scales optimized (l1O k 1-3 median/84th; mpg_seed k 1-3 / 3-5.5): 1e-7
0.38/0.61, 0.21/0.39; 1e-6 0.38/0.76, 0.19/0.33; 5.7e-6 0.39/0.90, 0.18/0.30; 3e-5 0.42/0.95, 0.16/0.27; 1e-4
0.47/0.92, 0.15/0.25. Decision: `--nugget-min 1e-5` for forest_mpg7b/7ab (`train_forest_mpg7b.py` default; option
`--nugget` in `train_forest_mpg7.py`). forest_mpg7a keeps its bundle (nugget 1e-7): its DR1+hires chain uses it.

## 2026-12-19 — forest_mpg7a (A2, sampled kF_filt): accurate, but DR1+hires pins it to the kF-kF_filt hull edge

Evaluation pipeline `scripts/validation/emulator_eval/` (README); page `docs/reports/2026-12-19_emulator_forest_mpg7a.html`.
- GP hyperparameters were never optimized in `train_forest_mpg7.py` (and the 7b script): L-BFGS stopped after one
  iteration because the loss (~1e-4) gave gradients below pgtol. Loss now in %^2: 23 iterations, loss 0.93 -> 0.59.
  Retraining forest_mpg7 that way (`forest_mpg7_opt`) is not clearly better (L1O 0.43/1.11/1.42% at k 1-3 against
  0.42/0.99/1.79%, Delta2_p derivative spread at k=3 0.74 against 0.63): forest_mpg7 stays as it is.
- forest_mpg7a (kF_filt from each simulation's own z_rei, 4 sampled kF_filt nodes, kF_filt in the hull): L1O
  median/84th/max 0.33/0.82/2.09, 0.38/0.61/2.17, 0.60/1.19/1.84% (k 0.1-1, 1-3, 3-5.5); mpg_reio 1.84/1.14/1.82%;
  most universal Delta2_p derivative of the three (spread 0.18/0.42 at k 1/3; forest_mpg_gp 0.30/0.62).
- Mocks: Delta2_star shift -0.24 sigma (mpg_central), +0.13 (mpg_seed), -1.24 (mpg_reio; chi2 3.61 against 5.46 for
  forest_mpg_gp and 4.33 for forest_mpg7).
- DR1+hires: chi2 793.37 with the forest_mpg_gp covariance (forest_mpg_gp 786.58, forest_mpg7 797.40), 810.48 with
  its own. The best fit is on the training-hull boundary: exact-Hessian eigenvalue -61 along kF_filt_0 against kF_0;
  chi2 rises inward, infinite outward. The fit runs along the lower edge of the kF_filt/kF band of the simulations
  at every z (`filtering_plane.py`). A chain would be truncated by the hull. Not run further (decision pending).
- Wiring check `check_sampled_filtering.py`: NumPy and JAX agree (kF_filt exact, Arinyo < 1e-9); hull has 7 columns.
- forest_mpg_gp DR1+hires on the current baseline (`forest_mpg_gp/chain_4`, job 63507525, steps/tau 52): still two
  lobes in Delta2_star-n_star (one near the DR1 Gaussian, one at Delta2_star ~0.52); 8.7% of samples at gamma_1
  cube < 0.45 (Delta2_star median 0.514). Figure: `star_compare.py`.
- The pipeline's minimizers wrote into the production folders (`global_opt/<label>`, e.g. forest_mpg_gp/chain_5 is
  a pipeline minimizer); from now on `global_opt/emulator_eval/<label>`.

## 2026-12-19 — forest_mpg7b (linear mean + residual GP + blend): stopped, the blend makes it worse

ForestFlow `forestflow/emulator/arinyo_gp7b.py`, `scripts/training_emulators/train_forest_mpg7b.py` (uncommitted);
logs `$SCRATCH/ff_small_scales/mpg7b/logs/`. Step by step (grouped L1O loss = rms ln P1D, k 1-5.5 /Mpc; L1O per
simulation median / 84th / max at k 1-3):
- A/B (forest_mpg7's choices; mF or ln tau_eff input, blend off) reproduce forest_mpg7: 0.99%, 0.41 / 1.06 / 1.69
  (forest_mpg7 0.42 / 0.99 / 1.8). ln tau_eff instead of mF: no change.
- Log of every one-signed output (q1, av too): 2.37%, much worse (shared kernel). Log of -bias_eta and kp only ("mid"):
  0.81%, L1O 0.39 / 0.96 / 1.70 (k 3-5.5: 0.61 / 1.16 / 2.66), edge holdouts better in 9 of 12 (mpg_28 1.29 / 1.67
  against 1.79 / 2.83; worse: mpg_23 at k 3-5.5). Linear mean (GLS, sigma_beta2 25): 0.96% alone. Per-simulation
  offset term: no gain (dropped).
- The blend (w from the soft-min distance to the training rows, d0 = 2 x the largest held-out distance) acts inside
  the DR1+hires posterior: posterior emulator inputs reach 3.4 training sd from the nearest training row (held-out
  simulations at most 1.9); 19% of evaluations have w < 0.999 (min 0.73). Along rays the derivatives spike where w
  drops (the residual still carries curvature there) and the linear trend in log outputs grows exponentially: worse
  than forest_mpg7, which extrapolates smoothly. Blend not usable as designed.
- Minimizers (blend on): mocks chi2 2.74 / 2.54 / 4.32 (forest_mpg7 2.75 / 2.56 / 4.33), Delta2_star shift +0.11 /
  -0.53 / -1.04 sigma (mpg7 +0.12 / +0.43 / -1.51); data 817.13 with its own covariance (818.88), 796.96 with the
  forest_mpg_gp covariance (797.62; forest_mpg_gp 786.66). The data best fits are not locally convex (negative exact-
  Hessian eigenvalue), so they are not saved.
- State: `data/gp_emulators/forest_mpg7b.npz` is the unblended version (d0 = inf; its L1O covariance file is the
  blended one's, identical for held-out simulations), `forest_mpg7b_blend.npz` the blended one. Stopped by the user
  to discuss forest_mpg7a (free kF_filt) first.

## 2026-12-19 — forest_mpg7 on DR1+hires; the forest_mpg_gp blobs come from a short mF length scale

- **Minimizer, DR1+hires, current baseline (46 parameters, 802 points):** forest_mpg7 chi2 818.88 against
  forest_mpg_gp 786.66 (`forest_mpg_gp/chain_4`). Most of the +32 is the emulator covariance: the forest_mpg7 L1O
  covariance is ~4x smaller in rms (0.7% against 3.0% at k 1-3 /Mpc; 1.5% against 12.9% of the DESI variance),
  because its L1O errors are smaller. With the same covariance: forest_mpg_gp covariance 797.62 (mpg7) vs 786.66
  (gp); forest_mpg7 covariance 818.88 vs 805.02. So forest_mpg7 fits the data Delta chi2 = +11 to +14 worse at fixed
  covariance (`$SCRATCH/ff_small_scales/mpg7/data_check/swap_cov.py`). At the forest_mpg_gp best fit forest_mpg7 gives
  1092; a minimizer from there stalls at 1089 (non-convex point). kF_filt is well inside its training range at both
  best fits (14-53% of it), so this is not an extrapolation in the 7th input (not covered by the hull check).
- **chi2_breakdown per-block chi2 do not add up to the total with emu_cov_type full** (forest_mpg_gp chain_4: 921.6
  against 786.66; forest_mpg7: 819.6 against 818.9): the blocks leave out the cross-redshift emulator covariance, which
  absorbs a coherent +1.3 sigma offset. Not a bug; the script now prints the sum and says so.
- **Data chain forest_mpg7** (job 63497788, `forest_mpg7/chain_1`, steps/tau 32.8, not converged): one mode.
  gamma_1 peaks at ~1.06 (0.97-1.17), away from the gamma_1 hull wall near 1.2; Delta2_star (blinded) median 0.487,
  5-95% 0.411-0.558, and the same for gamma_1 below and above 1.05 (0.495 / 0.484). forest_mpg_gp chain_3 (48
  parameters, older baseline): gamma_1 piled at the wall plus a low-gamma_1 shoulder, Delta2_star 0.515 / 0.438 by
  branch. n_star -2.299 +- 0.043 (mpg7) against -2.326 +- 0.026.
- **Rays from the centre to posterior samples of forest_mpg_gp chain_3** (`scripts/validation/emulator_rays/rays.py`,
  4 samples per blob): along rays to the upper blob the P1D response wiggles at z ~ 3 (d ln P1D/dt changes by 0.05-0.1
  over dt ~ 0.3 at k = 1 and 4 /Mpc) inside the training hull; the per-input decomposition puts it in the mF term (and
  kF). forest_mpg_gp length scales: Delta2_p 5.1, n_p 25.8, **mF 0.23**, sigT 5.2, gamma 10.3, kF 2.5 training sd
  (forest_mpg7: mF 4.5). Main-blob rays leave the un-extended hull at t ~ 0.6 (n_p extension) but stay smooth there.
  So the upper blob is most likely an artefact of the rough mF response of forest_mpg_gp, not of the extrapolation.

## 2026-12-18 — forest_mpg7: ForestFlow GP with the filtering scale as a seventh input

Study and numbers: `scripts/validation/forestflow_gp7/README.md`. Decisions:

- **Targets and GP:** joint-z Arinyo fits (kmax_3d 4.5, kmax_1d 6 /Mpc). One shared ARD Matérn-5/2 of unit
  amplitude, zero mean on standardized targets. Hyperparameters minimize the grouped leave-one-simulation-out
  ln P1D error at k 1–5.5 /Mpc; the P1D-only objective is kept, since adding P3D gave no gain.
- **Seventh input `kF_filt_Mpc`:** the Gnedin & Hui filtering wavenumber from the sigT history. sigT is held
  constant above z = 4.5 and integrated up to a common z_r = 15 for every simulation; z_r = 15 gives the best
  84th percentile of L1O. It is computed from the sigT history, so there is no new inference parameter and no
  hull check (sigT is already in the hull at every z). The integral uses 8 Gauss–Legendre nodes (cup1d,
  4e-12 against 64 nodes) and 64 for training. kF itself must stay as an input: replacing it with kF_filt is worse.
- **Emulator accuracy, L1O P1D rms at k 3–5.5 /Mpc** (median / 84th / max over simulations): 0.60 / 1.11 /
  3.1% with forest_mpg7, against 1.25 / 2.96 / 11.7% with forest_mpg_gp. mpg_reio: 1.0 against 2.5%.
- **DR1+hires dr1cont minimizers** (exact-Hessian σ; mpg7 against gp):

  | mock | chi2 | Δ²★ shift | n★ shift |
  |---|---|---|---|
  | mpg_central | 2.75 / 2.69 | +0.12σ / +0.51σ | −0.50σ / −0.33σ |
  | mpg_seed | 2.56 / 2.37 | +0.43σ / +0.76σ | −0.52σ / −0.45σ |
  | mpg_reio | 4.33 / 5.75 | −1.51σ / −0.82σ | −0.25σ / −0.61σ |

  On mpg_reio, Δ²★ is −16% (mpg7) and −14% (gp) off for both emulators. The mpg7 σ there is smaller
  (0.037 against 0.061).
- **Production chains** (GPU, 94k steps, steps/τ 39–45), posterior mean − truth in posterior σ:
  mpg_central −0.15 / −0.32 (Δ²★ / n★), mpg_seed +0.15 / −0.55, mpg_reio −0.66 / +0.60. So the mpg_reio
  minimizer offset is a projection effect. The IGM is recovered within 1σ on mpg_central and mpg_seed. On
  mpg_reio the four-node T0 misses the sharp z = 3 peak (1.32 against 1.52 × 10⁴ K) and γ is 1–2σ high at
  z 3.5–4.
- **forest_mpg_gp chains, same baseline and setup** (2026-12-19, jobs 63488608–10, steps/τ 43–52):
  mpg_central +0.27 / −0.30, mpg_seed +0.48 / −0.39, mpg_reio −0.39 / +0.28. forest_mpg_gp posteriors are
  tighter (sd Δ²★ 0.045 against 0.050, n★ 0.035–0.037 against 0.038–0.046), and it does better on mpg_reio,
  the mock where a filtering-scale input should help most. Neither follows the mpg_reio T0 peak. So on these
  mocks forest_mpg7 brings no gain over forest_mpg_gp.

## 2026-12-11 — JAX backend: same likelihood, faster minimizer and emcee; NUTS fails on DR1+hires at the hull

The compiled DR1+hires `forest_mpg_gp` likelihood (`numerical_backend: jax`, plan
`scripts/validation/jax/`, T0–T10) agrees with NumPy to |Δ ln P| < 2e-9 (data, mpg_central mock),
with identical support decisions. Measured on 14 CPU cores:

- **Speed:** a value costs 4.7 ms (NumPy 70 ms), a value plus gradient 12 ms, a residual Jacobian 97 ms, and a batch of 512 points 0.86 ms per point.
- **Least squares with exact Jacobians:** reaches the same minimum from 3 starts (chi2 785.32–785.49), 5–16× faster end to end. Nelder–Mead now dominates the run.
- **emcee:** JAX and NumPy give bit-identical chains from the same seed and walkers; JAX is 32× faster (108 walkers: 10.8 s against 349 s for 60 steps).
- **NUTS on the DR1+hires baseline fails:**
  - 1997 of 2000 transitions are divergent, R-hat is 1.61 and ESS is 7.
  - The posterior lies against the training-hull wall (`hull_reject: true`): the edge is a median 0.33σ away along random posterior directions. Every trajectory hits the `-inf` wall.
  - The mpg_central DR1+hires mock does a little better but still fails: 77% of transitions are divergent, max R-hat 1.04, min tail ESS 47 in 4 × 2000 draws (6100 s). Every draw lies within 0.02 of a hull face.
  - Δ²★ and n★ do pass R-hat and ESS there: σ = 0.0358 and 0.0255 (Gauss–Newton 0.0331 and 0.0282).
  - Use emcee there; changing the support (soft hull, wider margin) would be a separate decision.
- **Quadrature and grids:** doubling the k–mu Gauss–Legendre nodes, widening k_perp, doubling n_k_emu or doubling the rebin factor moves chi2 by at most 0.04. The quadrature is converged for DR1+hires.

## 2026-12-10 — The Nyx IC correction biases Nyx mocks: not applied any more

nyx_central, DR1, production setup (DR1 contaminants, cosmic variance), minimizers:
Δ²★ / n★ shift with the nyx_team IC correction → without: lace_mpg −0.59σ / +0.43σ → +0.05σ /
−0.18σ; forest_mpg_gp −1.67σ (−0.8σ from other starts) / … → −0.21σ / +0.40σ. The IGM-only χ² at
the true cosmology and contaminants barely changes (lace 17.7 → 17.5, forest 16.4 → 14.3): the
correction's k-shape (2–4%, falling between k ≈ 0.003 and 0.01 s/km, growing with z) is what both
emulators leave as residual, and once the IGM and contaminants are free it goes into Δ²★. The
correction itself is measured right (nyx_3 / nyx_3_ic at the same mean flux lies on the Nyx team's
C), so the single- vs two-fluid difference of Nyx is not the Nyx vs MP-Gadget difference the
emulators see. Decision: `mock_ic_correction: null` by default
(`scripts/validation/mocks_dr1cont/plot_igm_only_residuals.py`, report 2026-12-10_ic_correction).

## 2026-12-10 — ACCEL2 truth: ours is right, the archive's star values are not

ACCEL2 (arXiv:2407.04473, Sec. 2.2: "Planck 2016: Ωb=0.0487, Ωm=0.31, H0=67.5, ns=0.96, σ8=0.83",
the same for all six frontier boxes) and the CGAN boxes (Jacobus et al. 2023) share this cosmology.
LaCE `_accel2` gives Δ²★ 0.3588, n★ −2.3057; the archive's CGAN entries agree (0.3589, −2.3058),
but its ACCEL2 entry has 0.3531, −2.3001 and no ns/Ωb attributes. Those values correspond to
roughly ns 0.9645, σ8 0.82 (0.3531, −2.3012): the archive's ACCEL2 star attributes were computed
with other parameters. Keep our truth; do not use the archive's ACCEL2 star values.

## 2026-12-10 — Mock misses: the injected contaminants, not the emulator or the smoothing

DR1-only noiseless mocks, minimizer, shifts in DR1 widths (0.0528 / 0.0436);
`scripts/validation/paper_mocks/README.md`, Mock table report.
- DR1-paper result reproduced: with the paper baseline (exp amplitudes, null
  contaminants, no cosmic variance) lace_mpg recovers mpg_central and mpg_seed
  within 0.06 sigma (chi2 < 1); forest_mpg_gp does as well (and better on
  nyx_seed, -0.07 / +0.12 against +0.75 / +0.50). The paper's own numbers
  survive only in `data/zenodo/fig_10a.npy` (chains deleted).
- nyx_central: every null-contaminant fit, either emulator, either amplitude
  form, with or without cosmic variance or smoothing, DR1 or DR1 + hires,
  recovers Delta2_star within 0.3 sigma (n_star 0.4-1 sigma low). The -1.3 to
  -1.7 sigma miss appears only with the DR1 best-fit contaminants injected.
  Same miss DR1 and DR1 + hires (-1.67 / -1.64): not small scales.
- The miss is a flat valley, not a local minimum: six forest_mpg_gp starts
  (truth, fiducial, lace_mpg minimum, 3 random) end at -0.71 to -0.95 sigma
  (n_star -0.99 to +0.42), chi2 1.75-2.43; the production run sat at -1.67
  sigma with chi2 1.24. One minimizer run is uncertain by ~1 sigma here.
- Both emulators pay the same at the truth: IGM-only chi2 with cosmology and
  contaminants at the truth 16.4 (forest) and 17.7 (lace_mpg) against free fits
  1.2-3.5. Each is ~20-25 worse at the other's minimum: they disagree in P1D,
  fit equally well, and escape along different directions (lace_mpg -0.59 sigma).
- MPG hypercube: mpg_18's +1.7 sigma miss comes entirely from the hires bins
  (DR1 only: -0.01), where forest_mpg_gp extrapolates beyond its Arinyo fits and
  falls 2-6% below the simulation at k >~ 4/Mpc; mpg_14, 7, 13 keep -0.9 to
  -1.5 sigma on DR1 alone, with chi2 at the truth 160-470 (mpg_central 12).
- Not the cause: the LaCE smoothing of the mocks (raw P1D: chi2 100-155 and
  larger shifts, n_star up to +2.2 sigma), the GP (<= 0.06% from its Arinyo
  target). In the DR1 range the smoothed mock, Arinyo fit and GP agree to <~0.3%.

## 2026-12-09 — The forest_mpg_gp predictive variance is not a calibrated error

`scripts/validation/gp_variance/` (notebook `gp_variance_vs_l1o.py`, the 31 l1O
GPs). In transformed Arinyo space the GP gives one sigma for all 8 outputs
(shared kernel), but their l1O errors differ by 20x: std of error / sigma is
0.12 for `bias` and 0.65-2.5 for the others (q2 2.5). Propagated to P1D
(30 sims x 11 z, the set behind cup1d's l1O covariance), the GP sigma is 7-9%,
flat in k, against an actual l1O error of 1.3-2.3%: 4-5x too large, dominated
by the `bias` step (P1D ~ bias^2). Per-output rescaling leaves it 2-3x too
large, because the parameter errors are correlated and cancel in P1D. The GP
sigma does rank which simulations are hard (Spearman 0.75 in parameters, 0.77
in P1D). Decision: keep the l1O covariance; the GP variance cannot replace it.
A position-dependent rescaling of the l1O covariance by the GP sigma is
possible but not adopted.

## 2026-12-09 — With the DR1 contaminant truth the n_star shift is small

`scripts/validation/hcd_boundary/predict_shift.py` predicts the prior-volume
shift from a best fit alone (Laplace approximation in the amplitudes A, where
the model is linear: Gauss-Newton Hessian, n_star = n_true + beta.(A - A_true),
<A> from sampling the 14 amplitudes under the prior on A >= 0; ~5 min).
Validated on the DR1 + hires null-truth forecast (30000-step chain): flat A
+3.06 vs +3.12 sigma, flat s (square) +2.06 vs +1.72, flat log A +1.32 vs
+0.72 (ESS 46); absolute shifts and widths are ~1.5-2x too large, so it is
semi-quantitative. With the DR1 best-fit metals and HCD as truth it predicts
for square amplitudes +0.76 sigma (DR1) and +0.25 sigma (DR1 + hires); for log
amplitudes -1.4 and -2.1 sigma (the log prior pulls the weak amplitudes to 0,
n_star low: the sign of the real DR1 log chain, median 0.6 sigma below its
best fit); for flat A +2.1 and +1.6. The debug chains (4000 steps, acceptance
0.13, not converged) give +0.2 sigma (DR1) and +0.2-0.3 sigma (DR1 + hires).
The null-truth bias is thus mostly a feature of a truth the data exclude;
square amplitudes are the least biased option for a realistic truth. The
+0.25 sigma is partly a cancellation and depends on the true amplitudes
(scaling them x0.5 / x1 / x2: DR1 + hires +0.81 / +0.24 / -0.01 sigma, DR1
+1.28 / +0.78 / +0.19; flat A +2.2 / +1.5 / +1.0). Per amplitude (DR1 + hires,
x1): amplitudes at zero push n_star up (sub-DLA z = 2.2 +0.20, small DLA
+0.11 / +0.13, sub-DLA z = 4.2 +0.05), amplitudes measured at 0.3-1 sigma pull
it down through the A^-1/2 weight of square amplitudes (LLS -0.06 / -0.04,
large DLA -0.08 / -0.04, SiIIa-SiIIb -0.05). Metals contribute < 0.05 sigma in
total (f_Lya_SiIII is measured at 11 sigma; its large beta per unit A is
irrelevant). On the real DR1 + hires baseline fit (blinded,
`$SCRATCH/baseline_20261208`, square amplitudes) the predicted shift of the
n_star marginal from the best fit is +0.15 sigma (flat A +1.27, log A -1.69);
the amplitudes at zero (sub-DLA z = 2.2 +0.31, large DLA z = 4.2 +0.22) are
offset by those measured at 0.4-1 sigma (small DLA -0.10 / -0.23, LLS, SiIIa-
SiIIb). The baseline debug chain (4000 steps, not converged) has the marginal
0.2-0.3 sigma below the best fit: both at the <= 0.3 sigma level. Square
amplitudes keep the prior-volume effect on n_star small for these data.
A noiseless forecast with these best-fit contaminants as truth gives the same
prediction (+0.12 sigma square, +1.37 flat A, -2.08 log A).
The tool can be run on every data fit to flag projection effects.

## 2026-12-09 — All four HCD classes are needed; real data show no second minimum

Dropping the sub-DLA and DLA terms (only LLS, HCD_damp1, free) is not an
option. Noiseless DR1 forecast whose metal and HCD truth is the DR1 best fit
(`data/ics/DESIY1_QMLE3_lace_mpg_ic_global.npy`, matching Table D2 of
arXiv:2601.21432): the full model recovers the truth (chi2 0, n_star exact),
the LLS-only model ends at chi2 37 (30 with the extended hull) and shifts
n_star by -0.048 (+0.039 with the extended hull), i.e. ~2-3 sigma, with a sign
set by details. The data can tell the classes apart at ~5-6 sigma combined,
as in the DR1 paper (strong n_star shift when LLS and sub-DLAs are dropped).
Configs: `scripts/validation/hcd_boundary/make_dr1cont_configs.py`.
The n_star bias of null-truth tests is therefore measured next with the DR1
contaminant truth (full model), the case that matters for the data.
Minimizer multimodality (2026-12-08 entry) on real data: in the 20500-step
DR1 and DR1 + hires chains (log amplitudes, cup1d 51330ce) no sample beats the
minimizer start (Delta(-2 lnP) <= 0.02, same n_star), so no sign of a second,
better minimum there; the noiseless-mock minima are shallow (chi2 differences
of ~1-2), plausibly along the same flat HCD-n_star directions (not checked).
Literature (2026-12-09 reading of arXiv:2607.02498, 2507.20991, 2412.03503,
2405.00261): Jeffreys priors, non-flat volume measures and nuisance
orthogonalization reduce projection effects for unbounded nuisances; none
treats a parameter whose truth is at a physical bound (2507.20991 excludes it
explicitly). Only ITEM priors (2405.00261) choose bounded uniform priors, by
bias/coverage tests on mocks. For an amplitude entering linearly the Jeffreys
prior is flat in A, the worst of our options (+3.1 sigma in null tests).

## 2026-12-09 — n_star is biased high by the HCD amplitude boundary

Every 30000-step chain (noiseless forecasts DR1 and DR1 + hires, mpg_central,
mpg_seed and nyx_central mocks, all with null contaminants as truth) ends with
n_star 1.4-1.8 sigma above the truth; the debug chains (4500 steps) had not
moved there yet. Regressing n_star on the 14 square amplitudes A = s^2 over
the second half of each chain: the 8 HCD amplitudes shift n_star by +1.7 to
+2.0 sigma (each 0.2-0.4 sigma), the 6 metal amplitudes by < 0.1 sigma, and
the prediction at A = 0 is within 0.4 sigma of the truth. Cause: the truth
puts the HCD amplitudes at the prior edge A >= 0, so their marginal posteriors
sit at A > 0, and each is positively correlated with n_star (HCD adds
large-scale power, compensated by a bluer slope). A projection effect, not a
failure of the fit: the highest-lnP sample of the DR1 + hires forecast is at
n_star -2.284 (truth -2.297). The data are concerned too: in the DR1 + hires
baseline fit only HCD_damp1 is detected (s = 0.45 +- 0.11); the other HCD
amplitudes are within 1-2 sigma of zero (HCD_damp2_0 and HCD_damp4_1 at
s ~ 0.01). `scripts/validation/hcd_boundary/`.
The size of the shift is set by the prior on A (importance reweighting of the
DR1 + hires forecast): flat in A +3.1 sigma, flat in s (A = s^2, current)
+1.7 sigma, flat in log A (DR1 paper) about +0.7 sigma or less. A
reparametrization with a flat prior is a choice of prior and only moves the
shift; the log prior hides it in null mocks by favouring A ~ 0, which pulls
weakly detected amplitudes of the data to zero.

## 2026-12-09 — ACCEL2 mocks were built on the snapshot redshifts

`data_accel2.Accel2_P1D` had its two loaders' names swapped: `interp_to_cov=True`
(set by the factory) kept the 6 native snapshots instead of interpolating the
P1D in z to the data redshifts, so the DR1 + hires accel2 mock had 4 redshifts
(2.6, 3.0, 3.6, 4.0) instead of 11. Its IGM truth, cosmic-variance covariance,
minimizer fit and chains up to 2026-12-08 are invalid (kept as `*.4z_invalid`
on $SCRATCH); the broad, drifting accel2 posterior came from this. Checked:
mpg_central, mpg_seed, nyx_central and nyx_seed mocks have the 11 data
redshifts and the data k bins (mpg drops the lowest-k DESI bin per z, which is
below the box k_min: 678 vs 681 points).

## 2026-12-08 — The minimizer stops in different minima on noiseless mocks

On noiseless nyx_central with the cosmic-variance covariance, minimizer starts
at the fiducial point and at the truth end in minima about 1 sigma apart in
n_star, and the lowest chi2 is not always the one from the truth (DR1: chi2
2.26 at n_star -1.23 sigma from the fiducial start, 4.55 at -0.14 sigma from the
truth; DR1 + hires: 11.04 at -0.39 sigma vs 9.96 at -0.02 sigma). Decision: mock
(and data) results are quoted from the chains, not from the minimizer; the
minimizer only provides the chain start.

## 2026-12-07 — Quadratic amplitudes adopted for DR1 + hires

HCD and metal amplitudes A = s^2 (`otype: square`): on DR1 + hires
(ForestFlow, minimizer) Delta2_star and n_star move by +0.03 / +0.08 sigma vs
log amplitudes (chi2 791.70 vs 791.48), within the agreed 0.1 sigma, so they
are the DR1 + hires baseline. Noiseless forecasts then have chi2 = 2e-10 at
the truth. `scripts/validation/quadratic_amplitudes/`.

## 2026-12-07 — Emulator derivatives near the centre

Small steps (0.05-0.4 training std) from mpg_central at z = 3, inside the
hull: forest_mpg_gp derivatives change smoothly with the step (<= 2% for its
own input at 0.05 std); lace_mpg's d ln P / d n_p changes by ~45% already at
0.05 std (+0.05 and -0.05 differ by 88%), i.e. the GP wiggles on scales far
below the simulation spacing. Details: `scripts/validation/emulator_derivatives/`.

## 2026-12-07 — Emulator derivatives in the extended hull

`scripts/validation/emulator_derivatives/`: at training points shifted by the
DR1 + hires `hull_extend` (n_p +- 0.08, Delta2_p x (1 +- 0.2)), d ln P / d n_p
and d ln P / d ln Delta2_p keep their k shape (corr >= 0.92) and size (-20% /
+35%) for forest_mpg_gp and lace_mpg: no reversion to the GP mean. The n_p
derivative is the least stable (k-independent offset changes by 30-100%).

## 2026-12-07 — Null contaminants in forecasts

The noiseless forecasts have chi2 = 0.097 at the truth because the fit's
null metal amplitudes (log, -10) differ from the truth's (-20); -20 gives
1e-11. Quadratic HCD amplitudes (A = s^2, exact null at s = 0) do not change
it: the HCD was not the source. Forecast recovery is the same with log or
quadratic HCD (Delta2_star, n_star, mean flux, T0, gamma within 0.02 sigma).

## 2026-12-07 — Cost of analytic marginalization of the HCD amplitudes

- First implementation (`Likelihood._marg_templates`): one observation-model
  call per template (a = 0 plus 8 unit vectors = 9 emulator calls) was about
  4x slower per likelihood evaluation than sampling the amplitudes
  (DR1 + Karacayli2022, `forest_mpg_gp`: 186 s vs 44 s per 1000 evaluations).
- Fix: stack the 9 variants along the batch axis and call the emulator once
  (`_tile_rows`). The emulator cost depends on the cosmology/IGM inputs,
  which are the same in the 9 variants, not on the contaminant amplitudes.
  After the fix: 0.247 s vs 0.230 s per evaluation (+7%), still exact
  (stage 0: |d chi2| < 1e-11).
- Rule: an "extra" evaluation of the observation model that only changes
  linear contaminants must reuse the emulator call; always time it against
  the sampled version before adopting it.
- Caveat: the Gaussian marginalization has no positivity bound. Most HCD
  amplitudes other than `HCD_damp1` have large P(a < 0) under it, so it is a
  different prior from the flat positive one of the sampled runs.

## 2026-12-07 — HCD amplitude parametrization

- Log amplitudes (`otype: exp`, `HCD_damp* = -10` as null) have a prior
  ~1/A, which is not integrable at A = 0: undetected amplitudes wander to
  very negative log values and slow chain convergence.
- Linear amplitudes (`otype: const`) with flat priors `[0, max]` behave
  well and reach chi2 792.46 (log baseline 792.48), but put a hard wall at 0.
- Candidate under discussion: A = s^2 with s >= 0 (flat in s, i.e. prior
  ~A^(-1/2) on A: integrable, positive, nearly linear away from 0).

## Chains with square amplitudes: initialization and burn-in (2026-12-08)

- At the null s = 0 of `otype: square` amplitudes the Gauss-Newton curvature
  vanishes (dP/ds = 2 s template), so walkers drawn from the Gauss-Newton
  covariance start over the whole prior of those amplitudes: forecast chains
  started at median ln P -4500 and needed ~15000 steps to relax.
  `mcmc.init_max_sigma` (0.05, cube) and `mcmc.init_region_prob` (0.68:
  walkers inside 2 Delta ln P < chi2_ndim quantile) fix the start.
- The adaptive burn-in must take its reference from the end of the chain: a
  transient covering most of the chain inflates an all-chunk scatter (cut at
  5250 instead of ~15000). Check `lnprob_full.png`.
- Forecast chains with the corrected burn-in: n_star +1.0 sigma (DR1), +1.5
  sigma (DR1+hires), steps/tau ~ 9: not converged, rerun with the new start.
- Nyx cosmic variance (Gaussian, 1000 realizations through the mock
  pipeline): sigma_CV / sigma_DR1 up to 1.2-1.6 at k = 0.0013 s/km, z <= 3;
  median 0.09. The smoothed seed - central difference is ~1.5x the prediction
  in the leading eigenmodes (problems.md #16).

## emcee moves: DESnookerMove is biased, DEMove is 5x faster than stretch (2026-12-09)

- emcee 3.1.6 `DESnookerMove` does not sample the target: its proposal is
  q = z + lambda (x - z) with Metropolis factor 0.5 (d - 1) log lambda, half the
  Ter Braak & Vrugt (2008) one, so walkers contract towards each other. On a
  correlated 53-d Gaussian (512 walkers; exact ln P mean -26.50, std 5.15):
  stretch -26.51 / 5.16, DEMove -26.51 / 5.13, DE 80% + snooker 20%
  -20.66 / 5.18, snooker alone -13.83 / 3.43.
- The DR1 + hires basecont forecast chain with DE 80% + snooker 20% (job
  62919293) sat at ln P ~ -14.5 against -23 for the stretch chain of the
  same posterior: the bias shows up as a ln P offset in the trace, while the
  n_star, Delta2_star marginals looked similar.
- Same toy, 20000 steps: tau ~ 155 (DEMove) vs ~ 800 (stretch). `mcmc.moves:
  de` is now pure DEMove. Check any new move on a Gaussian of the chain's
  dimension, and compare the ln P level with a stretch chain.
- Short chains cannot measure tau here: the stretch estimate grows as
  ~ steps / 10 (211 at 4000 steps, 900 at 12000).

## Burn-in of slowly mixing chains, and thinning of the contour plots (2026-12-09)

- `sampler_results.npy` kept the configured burn-in (500) and thinning (20),
  not those the adaptive rules used: reloaded chains drew "burn-in 500" in
  `lnprob_full.png`. They are now saved (`chain_burn_in`, `chain_thin`,
  `sampler_diagnostics`) and restored.
- The log-posterior burn-in rule (last outlier chunk of the first half)
  cut the realistic-contaminant productions at 6000 (DR1) and 4000 (DR1 +
  hires) steps; the median ln P levels off at ~8000 and ~6000 (tau ~ 2400,
  stretch moves), and with other chunk sizes the DR1 + hires cut jumps to
  13500. A "first entry into the band" rule gives the same 6000 / 4000. New
  floor: burn-in >= `mcmc.burn_in_min_tau` (3) x the largest tau, ~7100 for
  both (emcee: discard a few tau).
- The stored chain is thinned by tau/2 (~1000 steps: 24 steps x 512
  walkers), so the Delta2_star-n_star contours were noisy. `star_posterior`
  re-reads the star parameters from emcee_chain.h5 at ~500 steps per
  walker: same posterior, smoother contours.
- 2026-12-10: the stored chain now keeps at least `mcmc.stored_steps_per_walker` (250) steps per walker
  (`thin_from_tau`), so `blobs.npy` and `chain.npy` give smooth contours too (~70 MB per chain). Chains
  finished before keep 24 steps: read emcee_chain.h5 (`MockRecoveryPlotter`, `star_posterior`). Contours of
  correlated MCMC samples need a fixed getdist kernel (`smooth_scale_2D` 0.3 sigma): the automatic bandwidth
  treats the samples as independent and under-smooths.

## Simulation mocks with contaminants: bin averaging and mean flux (2026-12-09)

- The mock readers (`data_gadget`, `data_nyx`, `data_accel2`) applied the
  contaminants at the bin centres, while the likelihood averages its model
  over each bin. The SiIII oscillation (period ~0.003 s/km) changes within a
  bin: the contaminated-minus-null residual reached 2% (DESI bins) and 6%
  (hires bins), chi2 at the truth 14.3 -> 76.8 on mpg_central DR1 + hires.
  Invisible with null contaminants. The mock is now built as the
  likelihood builds its model (`BaseMockP1D.observed_binned`): simulation
  P1D (the loader's own interpolator) on 32 points per bin, observation
  model, uniform bin average. chi2 at the truth 16.2 (null mock 14.4; it
  was 14.3 with the Lya P1D at the centres).
- The metal terms scale with 1 / (1 - mF); the mocks used the mean flux of
  the `true_igm` history (mpg_central for Nyx and ACCEL2), now the
  simulation's own (`simulation_mean_flux`, from testing_data). For
  mpg_central it changes chi2 at the truth by 2 (76.8 vs 78.7 before the
  binning fix).
- Cosmic variance of a contaminated single-box mock: the variance is in the
  Lyman-alpha field and the contaminants multiply it, so the covariance is
  cov_rel x outer(contaminated mock) (`mocks_dr1cont/prepare_mocks.py`;
  the stored `cov` is absolute, and the likelihood only checks the grids).
- One interpolator for every simulation mock (2026-12-09). MPG and ACCEL2
  interpolated ln P linearly in (z, k), Nyx with a cubic spline of P in k.
  Dropping every other k of the smoothed P1D (2x the spacing): ln P linear
  in k rms 0.20% / max 1.31% (MPG), 0.17% / 1.37% (Nyx); cubic spline of ln P
  in ln k 0.14% / 0.78% and 0.15% / 0.66%, best or tied everywhere (ACCEL2,
  finer grid: all ~0.09%). At the real spacing the linear version is off by
  up to 0.38% between nodes (MPG). Now `log_cubic_spline` per snapshot, ln P
  linear in z between snapshots (`simulation_p1d_at_z`, ACCEL2).
- Stretch vs DEMove on the real posterior (2026-12-09, DR1 + hires basecont
  forecast, 4000 steps each, same start): DEMove samples correctly (ln P
  plateau -22.7, stretch -22.8) and reaches it sooner (~1000 vs ~3000
  steps), but mixes no faster: tau estimates 290 (DE) and 211 (stretch), both
  the steps/tau ~ 11 lower bound of a slow collective mode; acceptance 0.07 vs
  0.14, hull rejections 19% vs 9%. The 5x gain of the Gaussian toy does not
  carry over. Decision: keep the stretch move (emcee default);
  `mcmc.moves: de` stays available.
- IGM truth of non-MPG mocks (2026-12-09): the IGM measured in the
  simulations cannot be used as the model truth. Mapped onto the model's
  histories, chi2 at the truth is 283 (nyx_seed), 1488 (accel2), inf
  (nyx_central: kF at its bound, outside the training hull), against 38, 80
  and 72 at the fitted IGM truth (4 nodes, simulation mean flux). Report IGM
  recovery against the fitted truth.
- `predict_shift.py` is qualitative only (2026-12-09): it predicted n_star
  shifts of +0.76 / +0.25 / +0.12 sigma for the three realistic-contaminant
  forecasts, the 30000-step chains measured +0.11 / +0.02 / -0.13 sigma. Use it
  only as a rough flag of prior-volume effects; the forecast chains settled
  the question for DR1 + hires, so it is not run again for this analysis.
- IGM truth of the single-box mocks (2026-12-09): it must be fitted on the
  same data combination (DR1 + hires) and at the simulation's own cosmology.
  The old one (DESI-only mock, old mock pipeline, Planck18 cosmology) gave
  nyx_seed an n_star shift of +0.76 forecast sigma that vanished (+0.08) with
  the corrected truth. On nyx_central the truth chi2 is flat beyond 3-4 IGM
  nodes per history (39.8, 38.6, 33.0, 37.3, 30.5 for 3, 4, 5, 6, 8 nodes):
  4 nodes are enough.
- Emulator errors are correlated between data sets (2026-12-09). The
  leave-one-out emulator covariance is a function of (z, k), so DR1 and
  hires share it: the likelihood now appends the data vectors and uses one
  joint covariance (`Likelihood._build_joint_covariance`): statistical and
  systematic errors block-diagonal per data set, emulator covariance full in
  (z, k) within and between data sets (`W_i cov_zk W_j^T` times the smooth
  P1Ds), cosmic variance (extra_cov_file) full. Before, DR1 and hires
  emulator errors were independent (two chi2 summed). Baseline chi2 at its
  saved minimum 791.70 -> 790.36; nyx_central mock 5.53 -> 5.92. The
  emulator correlation is high everywhere (median |corr| 0.8 between DR1
  and hires points), so the leave-one-out error is close to one smooth
  mode; the expected chi2 of a mismatch drawn from it is tr(C_emu C^-1) =
  5-7 on nyx_central, against 41 observed at its IGM truth (noiseless).
  `emu_cov_type` now defaults to "full" in the Likelihood class too.

- **Nyx single-fluid IC correction: what the Nyx team's C is (2026-12-09).** nyx_3
  (single-fluid IC) / nyx_3_ic (two-fluid, same phases) depends on how the two runs are
  compared. At the **same mean flux** (archive rescaling #1 of both runs: mF equal to 0.02%,
  each run's own T0 and gamma, equal to 1% and 0.1%) the ratio is 1.020 (z = 2.2), 1.029 (3.0),
  1.044 (4.2), 1.047 (4.6) at k > 0.003 s/km, which is 1/C of the Nyx team's
  `ref_nyx_ic_correction` to < 0.3%, including its turnover toward low k: C is
  P1D(two-fluid) / P1D(single-fluid) **at fixed IGM**, so `ic_correction: true` (model x C)
  turns a single-fluid (Nyx-emulator) prediction into a two-fluid one. At z = 4.2 the same-IGM
  ratio is the same within ~0.5% for all 14 rescalings with equal (mF, T0, gamma) in both runs
  (mF 0.27-0.47, T0 4600-14000 K, gamma 1.0-1.9). The **native** ratio (each run at its own
  mean flux; the single-fluid run has a higher mean flux by 0.6% at z = 2.2 to 11% at z = 4.6)
  is instead 0.976-0.932, below 1: it looked like C only by coincidence of size. For a mock
  whose IGM truth holds the recorded (single-fluid) mean flux, the consistent correction is
  the same-mean-flux one (mock x C, or / the fitted same-mF plateau 1.0293 + 0.0121 (z-3)
  - 0.0010 (z-3)^2); the native one goes with a two-fluid mean flux. Both ratios drop by ~7%
  on the 2-3 lowest modes of the box (k < 0.003 s/km); dividing the nyx_central mock by the
  native ratio with that step raised its chi2 at the IGM truth from 42 to 300. An earlier
  matched-mF attempt that interpolated between rescalings with different T0 and gamma was
  erratic: not usable.

## Emulator resolution correction from ACCEL2 does not help the Nyx mocks (2026-12-10)

- ACCEL2 frontier grid (grid code, single-fluid IC): at a common mean flux, P(52 kpc/h) /
  P(26 kpc/h) is −6% (k = 1/Mpc), −12% (2), −18% (3.5) at z = 3, growing with z; box size is
  a ≤ 0.6% effect at r50 (L160/L320). A smooth model of ln[P(r25)/P(r50)] (logistic in ln k
  plus k², coefficients quadratic in ln(1 + z)) fits to 0.2-0.3% rms, under both readings of
  the large scales (each run at its own mean flux, or both at the paper's mean flux with an
  amplitude term). Coded as `emu_resolution_correction` (default null).
- Applied to the MPG emulator, it makes nyx_central (IC-corrected) fit worse everywhere: IGM-only
  fit at the true cosmology χ² 56.8 → 364 (own mean flux) or 109 (same mean flux); minimizer
  χ² 4.6 → 20.2 or 10.8, Δ²★ −2.0 → −2.1 or −1.1 σ, n★ +0.5 → −1.1 or +0.1 σ. At the recorded
  IGM the MPG emulator is not short of small-scale power relative to Nyx: a grid-code
  resolution ratio is not the SPH (MP-Gadget) deficit. Not adopted.
- SPH form `sherwood_sph` (Sherwood, Bolton+17 Fig. A4: 40-2048 over 40-1024/40-512 interpolated to
  the MPG 59 kpc/h, fitted on the analysis k range) also makes things worse: Sherwood (the 40-2048
  run itself) minimizer χ² 7.0 → 15.3, Δ²★ −2.17 → −1.97 σ, IGM-only χ² 16 → 46; nyx_central 4.6 →
  7.1, −2.02 → −2.01 σ, IGM-only 23 → 57. Checked end to end (not a sign error): the model ratio with /
  without equals P(2048)/P(MPG) of the digitized curves to < 1%, and the mock is built without it. At
  the Sherwood truth the uncorrected model already has the 2048 shape (data / model flat in k to ~2%
  at z = 3, 4: 0.94-0.96, 1.10-1.06), and the correction tilts it by −10 to −25% at high k. Likely
  reading: the emulator inputs (kF, sigT) are measured in each training simulation, so a coarse
  simulation's smaller small-scale power is mapped to its own (lower) kF; fed a converged
  simulation's IGM, the emulator gives its converged P1D. A resolution correction on the output
  then double counts. The Δ²★ misses of Sherwood and nyx_central do not come from resolution.
- nyx_seed (same code, resolution, IC; other phases) recovers the cosmology with the IC
  correction alone (Δ²★ −0.19, n★ −0.01 σ, Δχ² 0.15 for fixing it), accel2 within ~1σ
  (+0.95, +0.84). The nyx_central shift (−2.0σ, Δχ² 6.6) is not a code or resolution effect,
  which would hit nyx_seed alike: its realization differs from the emulator's prediction in a
  way the Gaussian cosmic-variance covariance does not allow (problem 16), and the free
  contaminants take that difference (next item).
- With the contaminants fixed at the truth (no resolution correction), nyx_central recovers the
  cosmology: Δ²★ −0.21, n★ −0.49 σ at χ² 20.5 (the MPG leave-one-out maximum is 20.4). With them
  free, χ² 4.6 and Δ²★ −2.0 σ: the contaminants absorb the emulator-mock mismatch and drag
  Δ²★ with them. With the resolution correction and fixed contaminants the shifts change sign
  (Δ²★ +1.6 to +2.2, n★ −1.7 to −1.8 σ) at χ² 30-35.
- The Gauss–Newton σ of a single-box minimizer, with the box's cosmic variance, is smaller
  than the forecast σ (σ(Δ²★) 0.034-0.054 vs 0.043; σ(n★) 0.024-0.028 vs 0.039): curvature at
  the minimum underestimates the width with this many bounded nuisance parameters, so it is not
  a better yardstick. Forecasts with the box's cosmic variance added are run for that.
- Mock table (2026-12-10, `scripts/validation/mocks_dr1cont/README.md`): with either resolution
  form, the IGM-only χ² (cosmology and contaminants at the truth) of nyx_central, nyx_seed and
  accel2 goes from 11-23 to 82-107, and the baseline shifts get worse in every box (nyx_seed n★
  −2.4σ, accel2 Δ²★ +2.1σ). Sherwood (SPH, no correction) misses Δ²★ by −2.2σ (−1.4σ with the
  contaminants fixed; Δχ² 9.2 for fixing the cosmology): a Δ²★ miss is not specific to the Nyx code.

## Nyx cosmo_grid_14-17 are not usable as mocks (2026-12-10)

- They have no `native_parameters` group, only `new_thermal_lhd_0-3`: hypercube thermal points drawn
  independently at each z (T0 4600-27000 K and mean flux non-monotonic between neighbouring snapshots),
  not a coherent history. cosmo_grid_14 is also skipped by the LaCE reader (known to be wrong). The mock
  batch uses nyx_0-13, nyx_cgan_base, nyx_cgan_val and nyx_3_ic.

## Mock recovery against position in parameter space (2026-12-10)

- `scripts/validation/mocks_dr1cont/plot_shift_vs_params.py`: MPG hypercube and Nyx grid at their true
  (Delta2_star, n_star) and true IGM, coloured by the Delta2_star shift, sized by |n_star shift|, over the
  MPG prior and training hull.
- Both suites miss more toward high Delta2_star and steep n_star: MPG (in sample) up to -1.8 sigma
  (mpg_7, 13, 14, 17), the Nyx grid down to -2 to -4 sigma over a wider range.
- MPG true IGM is inside the hull at all z with no trend. All Nyx grid boxes and nyx_central have kF_Mpc
  above the MPG hull at fixed mean flux at z = 2.2-2.8 (kF 12-16 /Mpc vs <~11), at 3-7 of 13 redshifts,
  whether they recover well or not: being outside the hull does not predict the miss. Whether Nyx and
  MPG measure kF the same way is not checked.

## Least-squares minimizer and the flat cosmology profile of noiseless mocks (2026-12-10)

- `scripts/validation/minimizer_lsq/lsq_minimize.py`: chi2 written as whitened residuals (Cholesky of the
  inverse covariance, Gaussian priors as extra residuals), minimized with scipy `least_squares` (trust
  region, finite-difference Jacobian, 54 calls per step). Points outside the emulator hull return residuals
  of 1e3 (a wall); the Nelder-Mead polish behind it was never needed (0 of 120 fits).
- Speed: 25-80 s and ~1000-3000 likelihood calls per fit on the login node, against several thousand
  (1000 per restart) for Nelder-Mead. It lowered chi2 in 57 of the 60 rows of the Mock table, by up to 8 (nyx_6
  13.2 -> 4.9; mpg_7 5.1 -> 1.4). Nelder-Mead was stopping early in the flat valley.
- Without the wall, mpg_reio went outside the hull (chi2 3.21, sigT and kF at z 2.2-3.0); with it, from
  mpg_central's IGM it stalls against the wall (6.45), while from its own IGM it reaches 1.30 inside.
  The start matters: run two starts (previous best, simulation's own IGM) and keep the lower chi2.
- Two starts often end within Delta chi2 < 1 but 1-3 sigma apart in Delta2_star (mpg_7: 1.38 at -3.21 vs
  1.66 at -0.71; mpg_13, 14, 18, 24, nyx_seed). The profile along the cosmology is far flatter than the
  forecast width (a 2 sigma move should cost Delta chi2 ~ 4); if the marginal posteriors are as narrow as
  the forecast (not checked box by box), this is a volume effect (thin valleys in the nuisance directions).
  A single minimizer shift is therefore not a reliable bias estimate for these mocks; chains are.
- The spread between starts correlates with how many of a box's emulator inputs sit in the outer 10% of
  the training range (Spearman 0.50, p < 0.01); the shift itself correlates with neither that nor the
  distance to the nearest training simulation (`scripts/validation/mock_failures/parameter_space.py`).
- Why least squares stops early (`lsq_restarts.py`, mpg_reio from the default start of the minimize stage,
  chi2 1960): it ends at -2lnP 7.68 on `xtol` with |gradient| ~1e7. That is the hull wall: the point sits next
  to it, some finite-difference steps cross it (residuals 1e3), the Jacobian is garbage and the trust region
  collapses. Restarts end at the same point; a 3-point Jacobian (7.68) or diff_step 1e-2 (7.71) do not help.
  With `xtol` switched off it runs all 200 steps without moving (every trial step rejected), and a restart from
  its end does the same. Without the wall it converges properly (optimality 2e-3) to 3.21 outside the hull. The
  constrained minimum is on the hull boundary, where Nelder-Mead slides along the wall (5.23 after 11k calls,
  450 s). Tolerances are not the issue: the hard wall is not differentiable.
  Decision (2026-12-10): keep the hard wall and the Nelder-Mead check after least squares (default); no smooth
  penalty.

## Emulator accuracy on the MPG mocks at small scales (2026-12-10)

- `scripts/validation/mock_failures/emulator_small_scales.py`, outputs `$SCRATCH/mock_failures/emulator/`:
  full and leave-one-out (L1O) forest_mpg_gp against the Arinyo fits and against the smoothed measured
  P1D the cup1d MPG mocks use, at each simulation's own inputs.
- The fitted k range ends at 0.063 s/km (Karacayli2022 bins; DR1 0.028-0.041), below 6/Mpc at all z.
  There, L1O / mock - 1 is ~0.3-1% for most boxes, with coherent (all-z) offsets of 1-2% for mpg_13
  (+2.2%, DR1 range), mpg_18 (-1.6% / -0.9%), mpg_24, mpg_14, mpg_26, and -5% for mpg_28 (an edge box).
  These do not track the bias list: mpg_7 (0.3%) and mpg_0 (0.5%) are well emulated but biased.
- Above ~0.065 s/km (outside the data) the Arinyo projection falls 5-20% below the measured P1D for
  almost every box, mpg_central and mpg_seed included: a model limit to keep in mind before raising the
  hires k cut. The CH24 smoothing does not bias high k (it returns to the raw P1D above ~3-4/Mpc).
- L1O-predicted Arinyo parameters are within 0.4 training sigma of the fits for every biased box.
- DR1-only vs DR1 + hires Nelder-Mead shifts (old start): mpg_18 -0.01 vs +2.04 sigma, mpg_14 -0.85 vs
  -1.79, mpg_7 -1.00 vs -1.72 (to be redone with least squares).
- Emulator-exact mocks (full-GP P1D at each box's own inputs, no smoothing; `mock_failures/fit_emu_exact.sh`):
  chi2 0.2-0.9 and Delta2_star within 0.7 sigma from the own-IGM start for mpg_0, 7, 13, 14, 18, 24, central
  (real mocks: up to -3.2 sigma); n_star of mpg_24 stays at -1.4 sigma, and mpg_18 is still degenerate (+2.37 sigma at
  chi2 0.87 from mpg_central's IGM). So 0.3-1% emulator-simulation differences are enough to move the minimum by
  2-3 sigma along the flat direction. Even emulator-exact, chi2 at the true cosmology and IGM is 7-15 (8.2 for
  mpg_central, whose IGM is matched exactly): mock pipeline (ln P linear in z between snapshots 0.25 apart) and
  contaminant truth, absorbed by the nuisance parameters.
- ACCEL2 l320_r50 cosmic variance computed on its own mode grid (`cv_covariance.py --p1d_file`): diagonal 0.126-0.139
  of accel2's (l160), median 0.133; the 1/L^3 scaling (0.125) is ~6% low.

## Single-box cosmic variance and a doubled emulator error barely widen the forecast (2026-12-10)

- DR1 + hires forecast chains (`scripts/validation/cosmic_variance/forecast_cv/`, `$SCRATCH/forecasts_cv`,
  ~30k steps, steps/tau ~11; figure `scripts/validation/mock_recovery/plot_mock_recovery.py`):

  | covariance | sigma(Delta2_star) | sigma(n_star) |
  |---|---|---|
  | forecast (reference) | 0.0432 | 0.0381 |
  | + nyx_central cosmic variance x1 | 0.0436 (+1%) | 0.0400 (+5%) |
  | + nyx_central cosmic variance x4 | 0.0454 (+5%) | 0.0389 (+2%) |
  | emulator error x2 (no cosmic variance) | 0.0437 (+1%) | 0.0407 (+7%) |

- The cosmology error is set by the nuisance degeneracies, not by the data or emulator noise: neither term
  can absorb a 2 sigma single-box shift (nyx_central stays at about -2 sigma in Delta2_star with any of them).

## Production chains recover the truth where the minimizers did not (2026-12-11)

- 12 production chains from the least-squares minima (70k steps, steps/tau 11-13), posterior mean minus truth in the
  forecast sigma (0.0428, 0.0390): MPG variations curved +0.39/+0.05, growth +0.29/+0.03, neutrinos +0.37/+0.02, reio
  -0.81/-0.47, running +0.07/+0.24; nyx_central -0.93/+0.47, nyx_seed +0.19/+0.08, nyx_cgan_base +1.18/-0.33,
  nyx_cgan_val +0.95/-0.38; sherwood -0.80/+0.92; accel2 l160_r25 +0.82/-0.03, l320_r50 +2.02/-1.12.
- The minimizer shifts of the same boxes were up to 2 sigma (nyx_central -2.06, mpg_reio -1.58): with the flat
  cosmology profile, a single best fit is not the posterior. Read mock recovery from chains.
- ACCEL2 l320_r50 is the exception: its posterior (sigma 0.0276 / 0.0228, narrower than the forecast) is cut by the
  upper As prior bound (12% of the samples in the top 2% of the As range). Decision: result kept on record, box not
  used for validation any more. Also decided: no chains of the MPG problem boxes (mpg_0, 7, 14) and no retuning of the
  Arinyo fits beyond ~4/Mpc, given the chain results.
- Chain jobs finishing together left stale `.git/index.lock` files (git status in `code_versions` refreshes the index),
  which blocked `git pull`; `provenance._git` now runs git with `--no-optional-locks`.

## JAX on GPU and CPU: timings on Perlmutter, and MPI only when needed (2026-12-11)

- Same results everywhere: JAX matches NumPy to |Delta ln P| < 1e-8 on the A100 and on a CPU node (32 of 34 test
  points admitted by both, identical hull decisions); matched-seed emcee chains are identical; the T0 reference
  verifies on NERSC (its exact byte checks were replaced by value checks: stages agree to 2e-15, chi2 to 5e-13).
- Minimizer (least squares + Nelder-Mead check, DR1+hires, 3 starts, same minimum chi2 785.3-785.5): NumPy 172-478 s,
  JAX on a CPU node 15-36 s, JAX on an A100 3.7-7.3 s (compile: 7 s CPU, 17 s GPU, once).
- One posterior batch (scripts/validation/jax/t10_validation.py): A100 10 ms for 512 points, 15 ms for 2048, 47 ms for
  8192; CPU node (one JAX process) 128 ms for 512, 444 ms for 2048 (linear); NumPy 25 ms per point.
- emcee on the mpg_central mock from its minimum, 1000 steps (scripts/validation/jax/run_mpg_central_test.sh, jobs
  63012211/63012212): A100 JAX 57 ms/step (530 walkers, compile included), CPU node NumPy 128 MPI ranks 217 ms/step
  (512 walkers), CPU node one JAX process 182 ms/step. Same acceptance (0.16) and tau. Setup (data, emulator, before
  the chain) takes 5-7 min in every case. emcee's own per-step work dominates the GPU step (57 ms vs a 10 ms batch).
- GPU emcee step in steady state: 30 ms (3.0 s per 100 steps); the first 100 steps include ~25 s of compilation.
  Decision: GPU chains use 1024 walkers (`mcmc.n_walkers_gpu`). Measured on the production chains (jobs 63013889/90):
  71 ms/step with 1024 walkers, 2.4x the 530-walker step (not the ~20% the batch timing suggested): emcee's own
  per-step work (proposals, h5 writes of chain and blobs) grows with the walkers. 100k steps take ~2 h.
- Setup of 5-7 min is not a minimization: 283 s of it is LaCE building the MPG archive from 7,063 JSON files on CFS
  (80 s on a login node) to read the mock P1D.
- Walkers: tau in steps does not shrink with more walkers (stretch move) and the stopping rule counts steps, so more
  walkers do not finish a chain sooner. On GPU the batch is cheap (2048 costs 1.5x the 512 batch) but the whole emcee
  step is not (see above); on CPU linear.
- MPI: `cup1d.utils.mpi.get_comm()` returns MPI.COMM_WORLD only in a multi-task launch (PMI_SIZE,
  SLURM_STEP_NUM_TASKS ... > 1; CUP1D_MPI=1/0 forces), else a serial communicator without importing mpi4py. A
  single-process JAX/GPU run or a notebook no longer initializes MPI.

## MPG archive: one-file cache, and Cabayol23_fixp3d everywhere (2026-12-11)

- LaCE's GadgetArchive reads a single-file cache (`data/sim_suites/post_768/archive_cache_<postproc>.npy`, git-ignored)
  when it exists; it had never been built, so every run parsed 7,063 JSON files (80 s on a login node, ~280 s on a
  compute node). Built for Cabayol23 and Cabayol23_fixp3d with `LaCE/scripts/developers/save_gadget_archive_cache.py`
  (rebuild it whenever the post-processed files change): the archive now loads in < 1 s, and rebuilding the mpg_central
  analysis from its minimizer result takes 19 s on a login node.
- Cabayol23 has a bug in its P3D (up to 77% off); Cabayol23_fixp3d corrects it. Over all 12,210 rows, P1D_Mpc, mF, T0,
  gamma, sigT, kF, Delta2_p, n_p, alpha_p and f_p agree to < 5e-13: cup1d never reads P3D_Mpc from the archive (it
  drops it from the mock rows), so no cup1d result was affected. cup1d now uses Cabayol23_fixp3d for every MPG archive
  (mocks, `get_training_set`, `set_archive`); ForestFlow already trains on it. The hull cache file name keeps the
  "Cabayol23" label (its inputs are identical).

## Output folders: created when used, relative paths under an output root (2026-12-11)

- Building an `Analysis` from a YAML created a numbered `chain_N` folder at once, at the YAML's `out_folder`, which for
  the mock configs is relative (`./mock_<sim>/...`) and so resolved against the current directory: validation scripts
  run inside the repo left 162 empty `chain_N` folders in `packages/cup1d/mock_*` and `forecast_*` (removed; no Slurm
  job used them, the chains are in $SCRATCH via `--path_out`).
- Now `Fitter.save_directory` creates the folder on first use (saving, plotting), and a relative `out_folder` resolves
  against `cup1d.utils.utils.get_output_root()`: `$CUP1D_OUTPUT_ROOT`, else `$SCRATCH/out_DESI_DR1`, else the current
  directory (laptop). `./DESIY1_QMLE3/global_opt/...` therefore lands in `$SCRATCH/out_DESI_DR1/DESIY1_QMLE3/global_opt/...`,
  the existing layout. The Fitter's fallback folder moved from `cup1d/data/chains` to `<output root>/chains`.
- emcee prints its progress every `mcmc.progress_every` steps (5000), with the ms per step since the last line.
- The JAX scratch env (`$SCRATCH/envs/lace_jax`) is deleted: the `lace` env runs JAX on the A100 (jobs 63013889/90).

## emcee cost per step: the h5 writes, and the new baseline (2026-12-11)

- emcee 3.1.6 `HDFBackend` opens `emcee_chain.h5` and writes one row of chain, log_prob and blobs every step, in
  small chunks. Measured with a free likelihood (`scripts/validation/jax/profile_emcee_overhead.py`): 31 / 35 / 59 ms
  per step for 512 / 530 / 1024 walkers with the h5 file, 2.1 / 2.1 / 3.7 ms in memory. The mpg_central GPU chain
  with 1024 walkers took 71 ms per step: ~55 ms h5, ~12 ms likelihood, ~4 ms emcee.
- `cup1d.inference.emcee_backend.BufferedHDFBackend` keeps the steps in memory and writes them every
  `mcmc.h5_flush_every` (5000) steps, at the end and on SIGTERM. Same file bit for bit, including the random state
  and resuming (`tests/test_buffered_backend.py`); emcee's cost drops to 3.6 ms (512 walkers) and 5.7 ms (1024). A
  job stopped by SIGTERM after 95 steps wrote all 95.
- Convergence checks read the whole stored chain: every 10000 steps from step 10000 (was every 500 from 3000).
- Finishing a 43,000 x 1024 x 53 chain (18 GB in float64) on a login node takes ~7 min: ~5 min reading and
  computing tau, burn-in and thinning, ~1 min of figures. With 530 walkers it halves.
- 512 vs 530 walkers: same cost (emcee 2.1 ms, GPU batch ~10 ms): powers of two do not matter.
- mpg_central on GPU, 1024 walkers, ~43,000 steps: tau ~1850 steps with DE moves and ~3230 with the stretch move,
  both still growing (steps/tau 23 and 12). DE mixes ~1.7x faster per step at the same cost.
- Decision (2026-12-11): baseline `numerical_backend: auto` (JAX where supported), `mcmc.moves: de`, 530 walkers on
  CPU and GPU (`n_walkers_gpu: 0`); launchers `scripts/data/launch_sampler_gpu.sh` (A100) and
  `scripts/data/launch_sampler.sh` (one JAX task on a CPU node; `BACKEND=numpy` for 128 MPI ranks).


## emcee without blobs, burn-in at the end, derived.npz, IC correction in JAX (2026-12-15)

- The whole chain stays in memory (`BufferedHDFBackend`, preallocated when emcee grows the backend; 70k steps x 512
  walkers x 53 parameters is ~15 GB) and in `emcee_chain.h5` every 5000 steps. tau, burn-in and thinning at the end
  read memory, not the file; a stopped chain is read from the file once.
- emcee samples the log posterior only (no blobs: ~1 ms per step less at 512 walkers on the login-node test).
- Convergence checks estimate tau on the second half of the chain; the burn-in is decided once, at the end:
  max(log-posterior rule, 1.5 tau of the second half, `n_burn_in`). Problem #25 (burn-in jumping between checks) is
  gone with it.
- The stored chain keeps ~1500 steps per walker (`mcmc.stored_steps_per_walker`): 1500 x 512 = 768k samples,
  `chain.npy` 326 MB (float64) + `derived.npz` ~0.5 GB (float32 per redshift), so ~0.8 GB per chain.
- `derived.npz` (`cup1d.inference.derived`) replaces `blobs.npy`: Delta2_star, n_star (blinded) and, at each emulator
  redshift, Delta2_p, n_p (blinded with the same offsets), mF, sigT_Mpc, gamma, kF_Mpc (comoving) and ForestFlow's GP mean
  of the Arinyo coefficients (bias, bias_eta, q1, q2, kvav, av, bv, kp). JAX: compiled batch of 8192 samples
  (`CompiledResiduals.derived_batch`); NumPy: theory + ForestFlow GP. JAX and NumPy agree to 2e-5
  (`tests/test_jax_ic_derived.py`). Readers use `load_star_blobs` (falls back to `blobs.npy` for older chains).
- The Nyx single-fluid IC correction of the model (`ic_correction: true`) is in the JAX likelihood (a fixed factor per
  fine redshift); chi2 equal to NumPy to 1e-10 on nyx_central.
- Default total walkers `mcmc.n_walkers_total: 512` (CPU and GPU).
- chi2 at the mpg_central best fit 1.67 (saved) vs 1.87 (now): not chased further (decision 2026-12-15: the
  likelihood gives the same chi2 for the same parameters with the same code). ForestFlow e615192 is not the cause: it
  only matches the archive's Arinyo-fit rows by snapshot, with the same training values.

## Errors at the minimizer: exact JAX Hessian against the chains (2026-12-15)

- `estimate_mle_errors(method="exact")` (JAX): exact Hessian of -ln P and exact star Jacobian (13 s compile,
  0.2 s per call). It agrees with JAX Gauss-Newton within ~10% on 14 mock chains.
- Against the chain posteriors (`scripts/validation/hessian_errors/README.md`): within ~5-13% at the mpg_central
  and mpg_seed minimizers, ~25-35% too small at the least-squares minima of the other chains (median 0.77 for
  Delta2_star, 0.72 for n_star), mostly along IGM, HCD and As directions. Without the flat-prior curvature the
  minimizer is a saddle in 9 of 14 chains. At the chain mean the Hessian has eigenvalues of -300 to -900: the
  posterior is strongly non-Gaussian, so Hessian errors are a quick ±30% estimate, not a substitute for chains.
- Decision (2026-12-16): `errors.method: auto` by default: exact JAX Hessian, Gauss-Newton only with NumPy.

## GPU scaling of the new baseline (2026-12-16, job 63290619, A100, mpg_central)

- Batch posterior (median of 7 after a discarded first call): 4.0 / 8.4 / 11.4 / 12.4 / 24.1 ms for 256 / 512 /
  1024 / 2048 / 4096 points (16 us per point up to 512, 6 us at 2048-4096).
- DE chains of 250 steps, no blobs, chain in memory: 10.1 / 20.1 / 27.4 ms per step for 512 / 1024 / 2048 walkers
  (likelihood 8.5 / 17.4 / 23.4 ms in two half-ensemble calls, emcee and the rest 1.5 / 2.8 / 4.0 ms); flush of
  250 steps 87 / 174 / 345 ms (every 5000 steps in production: negligible).
- tau is in steps and does not shrink with more walkers, so the wall time to a given steps/tau grows with the walkers:
  512 walkers reach 70k steps in ~12 min (vs 4.4 h with NumPy on 128 CPU ranks); 2048 give 1.5x more samples per
  second but 2.7x longer per step.
- Decision (2026-12-16): 256 walkers (`mcmc.n_walkers_total`), up to 100k steps (`mcmc.n_steps`). The GPU costs the
  same per walker-step below ~1024 points (two batches of 128: 2.1 ms each), so 256 walkers run ~5.3 ms/step, twice
  the steps of 512 in the same time: 100k steps in ~9 min, steps/tau ~50 at tau ~1850, same number of independent
  samples (4.8 walkers per parameter for 53 parameters).

## Nyx archive cache (2026-12-16)

- Nyx mocks read `models_Nyx_Sept2025_include_Nyx_fid_rseed.hdf5` (3.2 GB on CFS) at every setup: 81 s on a login
  node. LaCE's `NyxArchive` already had a single-file cache, but it was never built, and its default place was the
  shared DESI data directory. It now looks first in `<LaCE data>/sim_suites/Nyx/` (next to the MPG cache) and
  `save_cache` writes there: 1.1 GB, 4.4 s to load from CFS. The MPG mocks already used
  `archive_cache_Cabayol23_fixp3d.npy` (283 s -> < 1 s). Rebuild with
  `LaCE/scripts/developers/save_nyx_archive_cache.py` when the HDF5 changes (the signature checks its size).

## Setup time, JAX for forecasts, one Nyx version (2026-12-16, `scripts/validation/setup_time/`)

- Setup on a login-node CPU: forecast 18.7 s (NumPy) -> 21.6 s on JAX with a warm compilation cache;
  mpg_central mock 49.6 s -> 24.5 s. Trimmed: O(N^2) Python loops building mock covariances (9 s) and
  inflating the full covariance in `set_icov` (6.5 s), whole-archive averaging in LaCE `get_testing_data`,
  and XLA compilation (persistent cache in `$SCRATCH/cup1d_jax_cache`, 6.7 s -> 0.5 s). All bit for bit.
- JAX now runs forecasts (`forecast_<label>`) and any fiducial cosmology (cosmo variations): chi2 equal
  to NumPy within 1e-11. Still NumPy only: DR1-only or hires-only data, other DESI estimators, emu_cov
  block/diagonal, BOSS HCD, SiVid metals, log amplitudes, other resolution models, kmax variations, LaCE
  emulators.
- One Nyx version for LaCE, cup1d and ForestFlow: `lace/configuration/versions.py` (`NYX_VERSION`,
  `NYX_FILE_STEM`), Sept2025_include_Nyx_fid_rseed. `get_training_hc` (was Mar2025, another nyx_seed),
  `simulation_star_params` and `Hull` (were Jul2024) now follow it.

## Emulator covariance of synthetic data, and mock noise (2026-12-16)

- The relative emulator error is defined against the Lyman-alpha P1D the emulator predicts. Data: scaled by
  the spline of the (contaminated) measurement, unchanged. Mocks: now by the smoothed simulation P1D averaged
  over the bins, before contaminants, resolution and noise (`BaseMockP1D.observed_binned`); forecasts: by the
  model with contaminants and resolution off (the emulator P1D, `p1d_emu_kms`). Before, both used the final
  synthetic P1D (no `P1Dsmooth_kms` was set). With DR1 contaminants the Lyman-alpha-only P1D is up to 22%
  below the observed one at low k (HCD), median 2.6-3.4%.
- `emu_cov_p1d: spline` reproduces the data procedure on synthetic data (spline of the noisy, contaminated
  P1D) for the lya-vs-spline test (next_steps).
- Bug fixed: `add_noise` perturbed only the per-redshift P1D, while the likelihood uses the full vector, which
  stayed noiseless; noisy mocks were noiseless in practice (no production run used them). The noise is now one
  realization of the full covariance (correlated across redshifts) in both: chi2 at the truth 0 -> 712 for the
  DR1+hires forecast.
- Resolution correction default (2026-12-16): `syst_data_labels: null` now applies `R_coeff` to the DESI
  measurements (readers DESIY1, Karacayli2024) and the mocks and forecasts on their layout, no longer to every
  data set (a config forgetting the key put the DESI correction on HIRES). Production configs already listed
  DESI only: same chi2 with the key or null (mpg_central DR1+hires, NumPy and JAX).

## Synthetic data: covariance scaled to the signal, emulator-error spline on the uncut grid (2026-12-16)

- `mock_cov_scaling: signal` (default) keeps the relative errors of the reference measurement for mocks and
  forecasts: statistical part times r r^T with r = (P + P_noise) / (P_data + P_noise) (DESI `PNOISE`),
  multiplicative systematics times (P / P_data)^2, additive ones (`*_ADD` columns) unchanged; P_data is the
  spline of the measurement. HIRES has neither noise power nor a split: all its covariance scales as
  (P / P_data)^2. The readers keep the whole measurement before cuts (`raw_layout`).
- The ratio depends on z (sqrt of the diagonal ratio, median over k): mpg_central on DESI 0.99 (z = 2.2) to
  1.21 (z = 4.2), on HIRES 1.05-1.24; nyx_central on DESI 0.95-1.08, on HIRES 1.02-1.21; the mpg_central
  forecast as mpg_central. The truths are above DR1 at high z, so the errors of earlier mock runs were too
  small there by up to ~20%.
- `emu_cov_p1d: spline` now follows the data: synthetic observed P1D on every usable bin of the uncut
  measurement (DESI up to Nyquist, HIRES k up to 0.1 s/km and z 2.0-4.6; mocks within the snapshot
  redshifts), noise there drawn conditionally on the kept noise (the kept data are identical in lya and
  spline modes, checked for 6 seeds), spline with the data settings, then the kept points. Spline against the
  noiseless P1D at the kept points, rms over seeds (uncut / kept only): DESI all 2.4 / 2.6%, 3 highest-k bins
  2.0 / 3.6% (forecast), 2.4 / 3.4% (mpg_central), 2.3 / 3.0% (nyx_central), 3 lowest-k bins 4.3 / 4.8%,
  3.2 / 3.4%, 3.9 / 5.3%; HIRES unchanged (5.9 / 5.8%: only 2 more k bins and 3 redshifts).
- Nyx snapshots beyond the data redshifts (z = 4.4, 4.6) borrow the covariance of z = 4.2 until the z_max cut
  (harmless: no measurement above 4.2).
- Mocks keep every data bin (2026-12-16): the loaders no longer drop the bins below the simulation's lowest k
  (MPG box fundamental 0.093/Mpc: 3 DESI bins at z = 2.2-2.6; Nyx and ACCEL2 boxes are larger and lost none).
  Below the grid the simulation P1D continues as a power law with the interpolator's local slope at the
  lowest k (dlnP/dlnk ~ -0.1); the chord to the next mode (0.186/Mpc, slope ~ -0.23) overshot the forecast at
  the truth by 0.8-1.2% (0.44-0.56 sigma) while the neighbouring simulated bins agree to 0.02-0.16%. Now:
  0.4-0.6% (0.23-0.28 sigma) from the forecast, 0.04-0.16% from a quadratic in (ln k, ln P) through the 4 lowest
  modes (`scripts/validation/setup_time/lowk_tail_check.py`). The same tail sets the first kept bins' averages
  where their lower edge is below the grid, so every mock moves slightly there.
- Summing the DESI systematic parts separately changed the data chi2 by 3e-10 relative (round-off); the data
  keep the original summation, bit for bit.

## GPU time: minimizer on CPU, output folders (2026-12-17)

- The GPU job of a configuration ran the minimizer first (~4 min from the model defaults on the DR1+hires
  baseline). Now: `sbatch scripts/data/launch_minimizers_cpu.sh <configs...>` (debug CPU node, 8 at once, JAX on
  CPU) writes each minimizer result, then `sbatch scripts/data/launch_sampler_gpu.sh <chain_N>` only samples
  (default limit 30 min).
- Bug fixed: `data_sampler.py --path_out` (always passed by the launch scripts) replaced every configuration's
  out_folder by the folder derived from the data labels, so configurations of the same data sets that differ
  otherwise (with and without `ic_correction`) shared one folder, and `--stage sample` on a YAML could pick up the
  other one's minimizer result and write to the same chain. `--path_out` now only roots configurations with
  `out_folder: null`.
- JAX now also covers DESI DR1 alone (one data set: its full covariance, `cup1d.numerics.likelihood.data_covariance`)
  and lace_mpg (`cup1d.numerics.lace_gp`: the GP mean of the two mean-flux experts, Matern 1/2, as array code,
  P1D basis and normalization table precomputed on the fixed k rows; equal to LaCE to 5e-13). chi2 JAX vs NumPy:
  DESI_only 1.2e-12, DESI_only_lace_mpg 6.9e-13, DR1 + hires 2.8e-12.
- DR1 paper baseline (`configs/cm2026/cm2026_base.yaml`) vs the DR1 + hires baseline (`hires_forestflow.yaml`),
  resolved settings: only the emulator (lace_mpg vs forest_mpg_gp), the contaminant amplitudes (exp vs square,
  7 families), the hull extension (none vs n_p 0.08, Delta2_p 0.2), kmax_ikms (none vs 0.07 s/km, which cuts only
  HIRES), syst_data_labels (equivalent: DESI) and the data sets.


## Mock posterior width: emulator, not covariance scaling (2026-12-17)

Exact-Hessian errors of the best fit (JAX, flat-prior curvature included), sigma(Delta2_star) / sigma(n_star):
data DR1 + hires forest_mpg 0.032 / 0.033, data DR1 forest_mpg 0.037 / 0.035, data DR1 lace_mpg 0.031 / 0.016;
nyx_central DR1 + hires mock with the signal-scaled covariance 0.034 / 0.030, re-minimized with
`mock_cov_scaling: none` 0.031 / 0.031 (`scripts/validation/posterior_width/`). The scaling barely matters
(+11% / -2%); the mock is as constraining as the data. Wider-than-DR1-paper posteriors come from forest_mpg:
on the same DR1 data it gives twice the lace_mpg error on n_star. The 100k-step nyx_central chain (0.047 /
0.042, not converged) is wider than its Hessian: non-Gaussian posterior.

## HCD amplitudes: log prior floor far below detectability (2026-12-17)

Log amplitudes put more posterior at A ~ 0 than square ones (DR1 lace_mpg: LLS median A 0.024 against 0.13;
20-33% of the log samples below 1e-3, metals unchanged), which narrows Delta2_star / n_star through the HCD
degeneracy: prior volume, not information (Hessians nearly equal). The detectable amplitude A_det
(Delta chi2 = 1, `scripts/validation/hcd_prior_floor/`) is 1.2e-3 (small DLA) to 1.3e-2 (LLS), the same for
DR1 and DR1+hires; the ln A = -10 floor sits 3.3-5.6 e-folds below, i.e. 34-56% of the log prior volume.
Decision pending: log amplitudes (user, 2026-12-17), with a floor tied to A_det.
Soft floor adopted for the HCD amplitudes: u = ln(A + 1e-5), otype `exp_soft` (user, 2026-12-17). Minimizer chi2
unchanged; exact-Hessian errors nearly unchanged for lace_mpg (0.0322 / 0.0130 against 0.0320 / 0.0127 with the -10
floor), larger for forest_mpg on DR1 (0.049 / 0.041 against 0.037 / 0.035, square). The prior-volume effect needs chains.

## Prior bounds of As/ns and tau_eff (2026-12-17)

- As/ns: with `hull_extend` (the DR1+hires baseline and its variations) the flat box is the training range
  extended as the hull (As 1.09-3.29e-9, ns 0.842-1.098), wider than the training mean +- 2, 2.5 or 3 sigma
  (As up to 2.81, 3.00, 3.19e-9): `cosmo_prior_nsigma` does not bind. Inside the box, `hull_reject: true` rejects
  points outside the (extended) training hull, which is the real limit. The DR1 lace_mpg log chain has 8% of its
  samples in the top 2% of As.
- tau_eff: the bounds (+-0.22 in ln tau, every node) are the 95th percentile of the training simulations'
  deviation from the fiducial history plus 5% (`prior_percentile`, `prior_margin`), without the tau x 0.9-1.1
  rescalings the emulators are trained on (`tau_prior_rescalings: false`). With the rescalings +-0.33; with the
  100th percentile +-0.32; both +-0.43. So narrower than the training coverage. tau_eff_3 has 20% of the DR1+hires
  samples in the bottom 2% of its range.
- Metal nodes, DR1+hires chain: the second node is prior-dominated for s_Lya_SiII and f_SiIIa_SiIII (posterior
  sd 0.20-0.22 of the prior width, 0.29 for a flat posterior), weak for f_Lya_SiII and f_SiIIb_SiIII (0.12-0.14);
  f_SiIIb_SiIII and s_SiIIa_SiIIb change by 2.5-2.7 sigma between the nodes.
- Metal nodes, minimizers on DR1+hires amps_soft (chi2 785.36, 53 parameters; exact-Hessian sigma(Delta2_star) /
  sigma(n_star) 0.0354 / 0.0331): one node for f_Lya_SiII, s_Lya_SiII, f_SiIIa_SiIII, f_SiIIb_SiIII chi2 +7.79 for 4
  fewer (p 0.10; 0.0355 / 0.0331); one node for all metals but f_SiIIb_SiIII and s_SiIIa_SiIIb chi2 +5.53 for 6 fewer
  (p 0.48; 0.0340 / 0.0328); one node for all metals chi2 +19.52 for 8 fewer (p 0.012; 0.0308 / 0.0371). The two
  evolving families need their two nodes; the other six do not.
- Updated priors (A0 = 1e-3, IGM 100th percentile + tau rescalings, hull Delta2_p 0.3), minimizers on JAX, exact-Hessian
  errors at each best fit: DR1+hires forest_mpg chi2 785.02, sigma(Delta2_star) / sigma(n_star) 0.0375 / 0.0323;
  DR1 forest_mpg 666.81, 0.0624 / 0.0615; DR1 lace_mpg 676.90, 0.0310 / 0.0131 (paper 0.030 / 0.012). An earlier run fell
  back to NumPy (JAX refused hull_extend 0.3, fixed) and gave Gauss-Newton errors (lace_mpg sigma(n_star) 0.026) that
  wrongly suggested the IGM priors were constraining n_star: they are not.

## Mock chains with the new synthetic-data settings and the model IC correction (2026-12-17)

9 GPU chains (DR1+hires, DR1 best-fit contaminants, signal-scaled covariance, forest_mpg, square amplitudes, old
priors; 256 walkers, 100k steps; burn-in >= 1.5 tau), none converged (steps/tau 24-36). Shift of the posterior mean
from the truth in posterior sd, Delta2_star / n_star: nyx_central -0.62 / +0.28 (model IC correction -0.58 / +0.24),
nyx_seed +0.66 / +0.04 (+0.66 / +0.03), nyx_3 -2.66 / -2.83 (-2.37 / -2.38), nyx_3_ic -2.01 / -3.22 (-1.99 / -2.81),
mpg_central noiseless +0.39 / +0.04. The model IC correction moves the posterior means by < 0.1 sigma; the shifts
change by up to 0.45 sigma through the widths. nyx_3 and nyx_3_ic miss either way.

DR1 chains with the new priors (soft floor, IGM full coverage, hull 0.3), blinded: lace_mpg sd 0.041 / 0.030
(steps/tau 26, acceptance 0.03), forest_mpg 0.062 / 0.041 (steps/tau 12, acceptance 0.01, unreliable).

## HCD amplitudes: one redshift node suffices; LLS amplitude below ~0.2 is prior-dominated (2026-12-17)

One node per HCD family: Δχ² = +0.12 (DR1 lace_mpg), +1.10 (DR1 forest_mpg), +0.45 (DR1+hires) for 4 fewer
parameters. Profile of f_LLS0 (DR1 lace_mpg): Δχ² ≈ 3 between A = 0 and the best fit A ≈ 0.2, flat below; the
soft-floor A0 only sets the prior weight of that flat region, and moves n★ by up to 0.9σ (reweighting).
Details: scripts/validation/hcd_prior_floor/README.md.

## Initial walkers (2026-12-17)

Around DR1 best fits, 90% of 1σ draws fell outside the training hull and the per-parameter cap of the spread
pushed in-hull draws beyond 1σ (median Δ ln P 35.6 vs 26.2): after 30 redraw rounds the remaining walkers were
halved towards the best fit (up to 2^-16), so every data chain since the JAX switch started compressed. Fixed in
`_initial_walkers`/`_admissible_walkers`: eigenvalue cap (8.8% of draws accepted) and large candidate pools.

## Baseline of 2026-12-18: one HCD node, exp_soft HCD floors per family, log metals

`configs/hires/hires_forestflow.yaml`: n_HCD_dampX = 1; HCD amplitudes in u = ln(A + A0) with a per-family floor
`fid_cont.HCD_dampX_soft_floor` (new key, default null = 1e-3): ln A0 = -2.5 for the LLS, -5 for sub-DLA, small and
large DLA (where the profile chi2 of each amplitude stops being flat, scripts/validation/hcd_prior_floor); metal
amplitudes in log A. Lower prior bound = ln A0 exactly (args.py no longer moves an exp_soft bound below it: A < 0).
DR1 lace_mpg minimizer (JAX, exact Hessian): chi2 677.49 with 49 parameters, sigma(Delta2_star) 0.032,
sigma(n_star) 0.020. Frozen test reference: DR1+hires initial chi2 795.686 (was 802.234).

Bug fixed on the way: `initial_parameters_from_results` with a different parameter set (e.g. a two-node fit as
start for the one-node model) copied values without converting their otype, so square amplitudes were clipped to
the upper bound of log/exp_soft priors (start chi2 1.4e6); it now converts through the saved otype.

## 2026-12-18: one general defaults file, burn-in 3 tau

- **Defaults:** `configs/cm2026/cm2026_defaults.yaml` is the single general default and holds the current model
  baseline (IGM priors at the 100th percentile with the tau rescalings, hull_extend n_p 0.08 / Delta2_p 0.3, one
  node per HCD family, HCD amplitudes exp_soft with ln A0 = -2.5 (LLS) / -5, metals in log A, one node for
  s_Lya_SiII). Layers add only the options of one kind of run: `cm2026_synthetic_layer.yaml` (forecasts and mocks),
  `cm2026_mock_layer.yaml` (mocks); the kind comes from the data labels. `hires_forestflow.yaml` only selects data
  and emulator; mock and forecast configs inherit the baseline.
- **Published DR1 analysis:** its model differs from the baseline, so all its configs (cm2026_base and its 33
  variations, the other configs/cm2026 and desi_dr1_tests files, the *_paper and CH24 mocks, the CH24 forecast,
  the Tan DLA config) take `configs/cm2026/dr1_paper_model.yaml` as base_config; all 87 resolve to the same values
  as before (checked config by config).
- **Option registry:** `cup1d/configuration/registry.py` checks that every option is declared in exactly one
  defaults file and read by the code, and that the code reads no undeclared option; unknown nested keys in a YAML
  now raise (none of the 249 configs had one).
- **dr1cont truths** follow the latest real-data analysis (best fit of DR1 lace_mpg chain_2 for now), in their own
  fitted parametrization; the fit uses the baseline, possibly with fewer nodes.
- **Burn-in:** 3 x tau (tau of the second half, then of the kept chain), replacing the log-posterior rule, which
  cut DR1 lace_mpg chain_2 at 38000 steps on one 250-step chunk at +0.9 in log P although log P is flat from about
  step 3000 (3 tau = 5423 steps, 52.8 tau kept).

## 2026-12-18: metal redshift nodes (DR1 lace_mpg minimizers, exact Hessian)

| fit | free | chi2 | sd Delta2_star / n_star |
|---|---|---|---|
| baseline, two s_Lya_SiII nodes | 49 | 677.49 | 0.0324 / 0.0201 |
| one s_Lya_SiII node (new baseline) | 48 | 677.11 | 0.0321 / 0.0194 |
| + one f_Lya_SiII node | 47 | 678.02 | 0.0310 / 0.0178 |
| + one f_SiIIa_SiIII node | 47 | 677.60 | 0.0318 / 0.0186 |
| + both | 46 | 678.15 | 0.0301 / 0.0183 |

k_Lya-SiII_1 (s_Lya_SiII at z = 4.2) is unconstrained in DR1 lace_mpg chain_2: one node for s_Lya_SiII is the baseline.
The one-node fit has a lower chi2 than the two-node one: that minimizer had stopped 0.4 above its minimum.
Configs: `$SCRATCH/metal_nodes/*.yaml`, results in `$SCRATCH/metal_nodes/<name>/chain_1`.

Bug found on the way: the true theory of synthetic data took the node count of the fit for every contaminant
family, so a truth with more nodes than the fit was cut to its last node value; it now keeps the truth's nodes
(`true_free_parameters`), and the reported truth of the fitted contaminant coefficients is the true history at
the fit's nodes (it was the fit's fiducial value, right only when mocks set the fiducial to the null truth).

## 2026-12-18: forest_mpg DR1 vs DR1 + hires on the new baseline (projection effects)

Chains (256 walkers, 100.5k steps, burn-in 3 tau): DR1 forest_mpg `DESIY1_QMLE3/DESI_only/forest_mpg_gp/chain_3`
(job 63415450), DR1 + hires `DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_3` (job 63415452).

| chain | steps/tau | acc. | chain sd D2* / n* | Hessian D2* / n* | (mean - best fit)/sd D2* / n* |
|---|---|---|---|---|---|
| DR1 + hires, forest_mpg | 55.0 | 0.08 | 0.052 / 0.026 | 0.032 / 0.025 | +1.10 / -0.43 |
| DR1, forest_mpg | 16.8 (not converged) | 0.02 | 0.077 / 0.045 | 0.039 / 0.029 | +0.85 / -0.05 |
| DR1, lace_mpg (chain_2) | 52.7 | 0.05 | 0.049 / 0.034 | 0.032 / 0.020 | +1.19 / +0.48 |

Hires makes the forest_mpg chain mix (tau 5040 -> 1732 steps) and halves the n* width, but it does not remove the
projection effect on Delta2_star: the posterior mean stays ~1 sigma above the best fit (0.058 vs 0.065 in absolute
terms) and the chain width stays 1.6 x the Hessian error. The Delta2_star posteriors are skewed with a shoulder
(DR1 + hires: peak near the best fit, shoulder ~+0.1 above). Script: `$SCRATCH/projection/projection_shift.py`;
figure `out_DESI_DR1/star_comparison/baseline_1218/`.

## 2026-12-18: the upper Delta2_star branch of forest_mpg is a second IGM mode; the main mode sits at training edges

Scripts in `$SCRATCH/upper_branch/` (walkers.py, gamma_split.py, training_distance.py, grid.py).
- Separator: gamma_1 (also tau_eff_1-3 lower, sigT_kms_1 higher). Branch with gamma_1 < 1.05: 21% of DR1+hires
  forest_mpg, 67% of DR1 forest_mpg, 89% of DR1 lace_mpg. Every walker visits both branches (~90-100 switches
  each), weight constant along the chain: not unconverged walkers.
- Delta2_star (blinded) low / high branch: forest_mpg DR1+hires 0.512 / 0.443, DR1 0.460 / 0.402; lace_mpg 0.507 /
  0.488. With forest_mpg Delta2_star depends on the IGM branch (~1.3 sigma); with lace_mpg barely.
- Training edges (6 GP inputs vs the 1650 MPG training snapshots, positions as a fraction of the training range):
  the forest_mpg DR1+hires main branch has n_p at -0.03 (below the training minimum, inside the hull_extend region),
  58-83% of samples per z outside the un-extended hull, violations nearly all involve n_p; gamma_0, gamma_1 stop
  at a hull wall near 1.2 (flat prior 1.27). The low-gamma branch: n_p at 0.10, 40-72% outside. lace_mpg: n_p at
  0.4-0.5, 10-30% outside.
- Minimizer DR1+hires forest_mpg (baseline with one node for f_Lya_SiII, f_SiIIa_SiIII) with hull_extend off:
  chi2 787.52 vs 787.04, Delta2_star -0.14 sigma, n_star +0.11 sigma: the best fit does not need the extension;
  the extension changes the explored volume only.
- The fitted Arinyo range (`fit_pflux.py`: P1D to 6/Mpc, P3D to 4.5/Mpc) vs the DR1+hires data: 4.4/Mpc (z=2.2) to
  5.4/Mpc (z=4.2). The ForestFlow archive already reads LaCE's single-file cache (1.2 s; 4.3 s with the fits).

## 2026-12-18: compatibility with Planck 2018 (unblinded, user request; only tensions recorded here)

Planck 2018 base_mnu plikHM TTTEEE lowl lowE (`planck_linP_chains/.../plikHM_TTTEEE_lowl_lowE_linP`), Gaussian fits
to both posteriors, tension from the difference of means against the summed covariance
(`$SCRATCH/planck_compare/planck_vs_chains.py`; figures `~/claude_figures/star_planck_unblinded_*.png`).
- DR1+hires forest_mpg: 1.3 sigma 2D (Delta2_star +1.1, n_star -1.6 sigma 1D). By gamma_1 branch: low 2.7 sigma,
  high (main) 1.3 sigma.
- DR1 forest_mpg (not converged): 0.2 sigma.
- DR1 lace_mpg: 1.6 sigma (Delta2_star +2.1, n_star +0.2 sigma).
- All above Planck in Delta2_star; adding hires pulls n_star below Planck. The raw DR1+hires posterior is cut by
  straight diagonal edges in Delta2_star-n_star (training hull / prior box), so its Gaussian is approximate.
- Restricting the hull does not remove the upper blob (`$SCRATCH/upper_branch/hull_scan.py`, 1500 samples of the
  DR1+hires forest_mpg chain; the hull is a hard prior, so a smaller hull = the same samples truncated, exactly).
  hull_margin 0.05 kept. With n_p extension 0.08: Delta2_p extension 0.3 -> 0 keeps 100% -> 80% of the upper blob and
  100% -> 79% of the main one (upper share 0.18-0.20). The upper blob's Delta2_p excess at z = 2.2 is within the 5%
  margin. Removing the n_p extension cuts the main blob harder (no extension at all: 39% of the upper, 19% of the main
  admitted, upper share 0.31). Mean Delta2_star (blinded) of the admitted samples 0.446-0.458 in every case (all:
  0.454). So the hull_extend-off chain is not needed to see this; the blobs are not a hull artefact in Delta2_p.
- Restricting one input at a time (training points pulled to their mean by s; `hull_shrink.py`, `hull_shrink_mf.py`):
  tau_eff (mF) separates the blobs: s = 0.12 / 0.14 / 0.16 admits 72 / 21 / 0% of the upper blob and 96 / 76 / 15% of the
  main one, always failing at z = 2.2 (upper blob mF there 0.828 median vs 0.822; s = 0.14 moves the training mF max
  0.883 -> 0.821). Restricting gamma or kF cuts the main blob first (kF s = 0.2: upper share 0.52). sigT: no effect.
- gamma_1 lies on a continuous curved degeneracy with tau_eff_1 (r +0.90) and sigT_kms_1 (r -0.82); the upper blob is
  its far end, the main end is cut by the gamma_1 hull wall near 1.2.
- What a 16% tau_eff shrink means (`hull_subsets.py`): training mF max 0.883 -> 0.812, the same as dropping every z = 2.0
  and 2.25 snapshot (0.813). The mean-flux rescalings (tau x0.9-1.1) move it by < 0.01: hull without them admits 92% of
  the upper and 82% of the main blob. Dropping the z = 2.0 snapshots cuts the main blob harder (65% / 34%).
- Mean flux of the blobs (`meanflux_blobs.py`): the upper blob has the higher mF (z = 2.2: 0.829 vs 0.822, z = 3.0: 0.713
  vs 0.692), closer to Turner+24 (0.836 +- 0.015 at 2.25, 0.710 +- 0.022 at 2.95); much lower gamma at z < 3. At every z
  the data mean flux is at the top of the training mF range.
- Cutting tau_eff_1 (flat prior +-0.43 from the training coverage with rescalings; upper blob 5-95% -0.22 to -0.13, main
  -0.14 to -0.05): tau_eff_1 > -0.16 keeps 20% of the upper and 99% of the main blob (mean Delta2_star 0.444 blinded,
  sd 0.045); > -0.14: 8% / 95%. That bound is far inside the old DR1 prior (+-0.22, 95th percentile without
  rescalings) and removes the solution whose mean flux is closer to Turner+24.

## 2026-12-18: arinyo_direct, the Arinyo model fitted directly (plan phases 1-4, minimizers only)

Plan `docs/plan_arinyo_direct_fit.md`; scripts and tables `scripts/validation/arinyo_direct/README.md`;
report `docs/reports/2026-12-18_arinyo_direct.html`.

- **Derived Arinyo coefficients in every chain (phase 1):** `derived.npz` stores the 8 coefficients, `beta = b_eta f / b_delta`
  and the growth rate at the data z and at z_ref = 2.33 (Lya BAO). Recomputed for both forest_mpg chain_3 (DR1+hires,
  DR1) from the stored samples (star values reproduced to < 1e-6). DR1+hires: both gamma_1 branches stay inside the
  training range; b_delta hugs the low-|b| edge at z >~ 3, kp the lower edge at low z; the branches differ mostly in
  q1, av, kvav. At z = 2.33 the forest_mpg chain gives b_delta = -0.112 (-0.119, -0.103) and beta = 1.68 (1.61, 1.75),
  close to the DESI DR1 BAO values (b_delta sigma8/sigma8_fid = -0.132 +- 0.006, beta = 1.55 +- 0.09).
- **Model decisions (user, 2026-12-18):** b_delta, b_eta power laws in (1+z)/4; q1, q2, kvav, av, bv, kp two nodes
  (log for the positive four); flat priors 2x the training range; metal mean flux fixed to the Turner+24 fit
  (chi2 0.80 / 22 points); emulator covariance of forest_mpg_gp kept (open question). 46 free parameters (forest_mpg 48).
- **Arinyo-exact forecast passes** (chi2 at truth 4e-26, fit 0.000, Delta2_star and n_star within 0.08 sigma).
  sigma(Delta2_star) = 0.096 (DR1+hires), ~3x forest_mpg: the b_delta^2-As degeneracy is only broken by the
  z-evolution and the small scales.
- **Emulator forecast fails** (data = forest_mpg at the DR1 best fit): DR1+hires chi2 19.4, Delta2_star +2.8 sigma,
  n_star +2.4 sigma; DR1 chi2 12.7, -1.3 / +2.4 sigma. The two-node / power-law histories cannot follow the GP's
  (chi2 305 at their best projection), the valley is flat with several minima, and the mismatch goes into n_star.
- **Data, DR1+hires:** chi2 797.00 against 786.27 for forest_mpg (2 fewer parameters); a second start from the
  forest_mpg best fit (chi2 1094) reaches the same point (max unit-cube difference 3e-4): one minimum. The fit leaves
  the training range: |b_delta| ~40% below it at every z (b_delta(2.33) = -0.072, beta(2.33) = 3.6 against
  BAO 1.55), b_eta beyond its edge at low z, av ~1.4 (training 0.1-0.9), kvav 3-8x, bv falling with z; three parameters
  sit on their prior bounds (ln|b(3)| lower, kvav high-z node upper, kp low-z node lower). Delta2_star moves +0.049
  (0.9 sigma of the forest_mpg chain), n_star +0.046 (1.8 sigma) relative to the forest_mpg chain median; direct
  sigma 0.087 / 0.050 (Hessian), rho 0.10. Reading: with the Arinyo form free the P1D prefers a low-bias, high-beta,
  strongly non-linear solution outside the simulations, so the training range (or a BAO bias prior) carries
  the information on b_delta; the forest_mpg fit is not explained by a better Arinyo history inside the range.
- **Data, DR1:** with the default 200 least-squares steps the fit stopped short (684.97); with 1000 (now in
  `arinyo_direct.yaml`) it converges at chi2 683.56 against 668.31 for forest_mpg (+15.2, 2 fewer parameters). The
  second start converges (ftol) to another minimum, chi2 688.24, at a very different cosmology: relative to the
  forest_mpg chain median, Delta2_star -0.121 / +0.105 and n_star +0.113 / -0.064 for the two minima (chain sd 0.077 /
  0.045; Hessian sd 0.073 / 0.057 at the best one). Both minima leave the training range in different coefficients
  (best: q1 = 0 at both nodes, kvav on its lower bound, b_v and k_p above the range; second: q1 ~1-2, q2 < 0, a_v ~0.05)
  and share low |b_delta| (b_delta(2.33) = -0.072 / -0.069) and high beta (2.9 / 4.0). DR1 alone does not determine
  the 16 Arinyo parameters; the cosmology of a direct DR1 fit depends on the start.
- **Smoke tests (login node, CPU):** both pass with `numerical_backend auto: jax` (DR1+hires: 30 steps, acceptance
  0.18, all ln P finite, derived.npz and figures written, 870 s, ~15 GB peak; DR1 chain_2: acceptance 0.15, 860 s).
  Because the best fits sit on prior bounds, most Hessian-drawn initial walkers fall outside the priors and are
  redrawn (217 of 256 DR1+hires, 247 of 256 DR1). Login nodes cap a user at 30 GB:
  three JAX runs at once (minimizer, second start, smoke test) got the smoke test killed without a message.

## 2026-12-18: arinyo_direct with 4 nodes, very wide priors, no emulator covariance (minimizer node scans)

User decisions (2026-12-18): no emulator, so no emulator covariance (`set_icov` zeroes it for `arinyo_direct`); very
wide flat priors on the Arinyo nodes (`fid_arinyo.flat_priors` in the defaults) and on As, ns ([2e-10, 1e-8],
[0.5, 1.5] in `arinyo_direct.yaml`; the emulator-training ones were 0.96-3.57e-9, 0.842-1.098); same kmax; 4 nodes per
coefficient (linear interpolation at z = 2.2, 2.73, 3.39, 4.2); node groups: biases together, q1-bv together, kp alone.
Do not read the BAO chains for now. Minimizers only (`scripts/validation/arinyo_direct/node_scan.py`, each fit started
at the previous best fit), no chain.

- **chi2 scale:** without the emulator covariance the forest_mpg best fits have chi2 2021.5 (DR1+hires) and 1545.9 (DR1)
  instead of 786.27 and 668.31 (same points, not refitted). The direct 4/4/4 fits reach 780.71 and 653.95 without any
  emulator covariance: the free Arinyo histories fit the data as well as the GP does with its own error budget.
- **DR1+hires node scan, emulator-training As/ns priors (greedy, AIC):** removing kp nodes costs +1.4, +0.8, +0.6 in
  chi2 (4 -> 1) but moves n_star from +2.3 to +4.0 sd of the forest_mpg chain and beta(2.33) from 1.9 to 0.9; with one
  node kp goes to its upper bound (~400/Mpc, no cutoff). AIC alone is blind to such flat directions: kp keeps 4 nodes
  (user), and node choices are judged also by Delta2_star, n_star and beta. Bias nodes 3: +5.5 (rejected); 5: -1.1.
  Others 3: +17.3 (not a minimum); 5: -8.3; 6: -13.6 (10 parameters).
- **Wide As, ns priors:** the 4/4/4 best fit is unchanged (780.71) but sigma(Delta2_star) from the exact Hessian grows from
  0.133 to 0.325: the training-range As prior was what broke the b_delta^2-As degeneracy. Then (DR1+hires) 5/4/4: chi2
  773.58 (-7.1 for 2 parameters), 4/5/4: 772.85, 5/5/4: 769.24. Delta2_star and n_star move between these by more than
  their own errors (n_star +0.06 -> +0.19 -> +0.08 relative to the forest_mpg chain median for 4/4/4, 5/4/4, 5/5/4);
  beta(2.33) stays 1.9-2.3, b_delta(2.33) -0.073 to -0.085.
- **DR1 has several minima:** 4/4/4 from the two-node best fit: chi2 653.95 (b_delta(2.33) = -0.031, beta = 16); from the
  training medians: 663.11 (b_delta -0.069, beta 0.21, Delta2_star 0.14 higher, blinded).
- **Reloading old results:** the two-node minimizer results saved `fid_arinyo.flat_priors: {}`; `Analysis.from_results`
  merges the new default priors into it and maps their best fit to another point (chi2 52068 instead of 797; problem #23).
  `node_scan.py` reads such results through their saved `parameter_bounds`.

## IGM node placement and the stepwise node test (forest_mpg7a, DR1+hires, CMA-ES; 2026-12-20)
- The cup1d minimizer stops 1-4 above the minimum on the hull edge (#29); all numbers here are CMA-ES
  (`scripts/validation/emulator_eval/global_min.py`, best of 2-3 seeds; outputs `$SCRATCH/emulator_eval/minimizer_study/`).
  The earlier node scan with the cup1d minimizer is superseded.
- Step 1 around 4 nodes everywhere (chi2 789.97): kF -1 +4.6, kF_filt -1 +2.5 (pressure needs 4); gamma -1 +0.5 but
  gamma +1 -2.9 (knot positions, not count); tau +1 -2.4 (n_star +1.7 sigma); sigT -1 +1.3, +1 -1.4. Table:
  `stepwise/table.md`. The user chose 5 tau_eff, 4 sigT, 4 gamma, 4 kF, 4 kF_filt; no further removal runs.
- Equal-information nodes (P^T C^-1 P per z bin, DR1+hires pooled): half the signal is below z 2.85, 9% above 3.6.
- Placement on that baseline (51 free): geometric 787.59 (n_star -2.295), linear 786.67 (-2.185), equal information
  788.19 (-2.319). chi2 differs by <= 1.5 (no discrimination), n_star by 0.13 (5 sigma of the 4-node chain).
  At least two basins in n_star (~ -2.18 and ~ -2.30): geometric also has a minimum at 788.54 / -2.183, linear at
  787.74 / -2.24; CMA-ES converges inside the basin it starts in, so seeds from one start do not prove the global
  minimum. With 5 tau_eff nodes the best fit is a poor summary of n_star: chains decide. Table: `placement/table.md`.
- Variations around 5,4,4,4,4 geometric (chi2 787.59, user's choice of placement): 6,4,4,4,4 best 788.16 (+0.57, one more
  parameter; minima at n_star -2.18 and -2.34 unblinded, 0.14 apart in chi2); 5,5,5,4,4 best 789.55 (+1.96, two more;
  three minima found, 789.55 / 789.96 / 790.35, with Delta2_star 0.35-0.45 unblinded). More nodes do not improve the
  fit (geometric layouts are not nested). IGM baseline settled (2026-12-20): 5 tau_eff, 4 sigT, 4 gamma, 4 kF,
  4 kF_filt, geometric nodes. The chi2 surface has several minima within ~1 that differ in n_star by up to 0.15:
  best fits alone cannot fix the cosmology; outputs `$SCRATCH/emulator_eval/minimizer_study/variations/`.
- Metal variations on the 5,4,4,4,4 IGM baseline (787.59; nested, 2-node metal knots at z 2.2, 4.2; best of 4 CMA-ES
  runs): all s one node (s_Lya_SiIII, s_SiIIa_SiIIb 2->1) +5.27 for -2 (keep 2); f_SiIIb_SiIII 1 node +6.48 (keep 2);
  f_Lya_SiII 2 nodes -0.86 (keep 1); f_SiIIa_SiIIb 1 node +0.98 for -1 (not needed; Delta2_star -0.22, n_star -0.09
  sigma). CMA-ES started exactly at a best fit can stall there (f_Lya_SiII 2 nodes: 3 runs stayed at 787.588 for 90k
  evaluations, the run from the other start reached 786.73): agreement of runs from one start is weak evidence.
  Outputs `$SCRATCH/emulator_eval/minimizer_study/metals/`.
- Metal baseline now f_SiIIa_SiIIb 1 node (788.57, 50 free; user 2026-12-20). s_SiIIa_SiIIb 1 node on top: 793.09, +4.52
  (keep 2; n_star -0.8 sigma). So in "all s one node" (+5.27) almost all the cost is s_SiIIa_SiIIb: s_Lya_SiIII with one
  node likely costs < 1 (not tested alone yet).
- Resolution at that best fit (R_coeff, 11 nodes, DESI only): smooth ~ +0.015-0.026 with a peak at z 3.6 (+0.035, Lya
  at 5590 A, next to the b/r dichroic 5660-5930 A) and dips at z 3.2 and 2.2.
- s_Lya_SiIII 1 node (on f_SiIIa_SiIIb 1 node, 788.57): 788.60, +0.04 for one parameter fewer, Delta2_star and n_star
  unchanged (< 0.1 sigma): the second node is not constrained. (The two runs started at the previous best fit stalled
  at 788.81; the run from the other start reached 788.60.)
- New-baseline chain (configs/hires/hires_forestmpg7a_base2.yaml, job 63560206, 100k steps, NOT converged: steps/tau 20.9,
  acceptance 0.05, tau(ns) 4182): Delta2_star 0.447 +- 0.038, n_star -2.320 +- 0.048 (blinded) vs the 4-node chain_2
  0.448 +- 0.033, -2.339 +- 0.024. A tail to n_star -2.18 (13% of samples above -2.25 vs 1.3% in chain_2), the second
  minimizer basin: higher n_star with higher HCD_damp1 (r +0.87) and lower tau_eff at every node (r -0.7). Figure
  `$SCRATCH/emulator_eval/minimizer_study/chains/star_base2_vs_chain2.png`. Not yet separated: 5th tau_eff node vs the
  metal changes.
- CMA-ES (own implementation) started exactly at a best fit can drift off a narrow valley and report its start as the
  result; fixed with elitist injection of the best point every generation (global_min.py, 2026-12-20).
- Analytic marginalization of R_coeff in JAX (2026-12-20; analytic_marg {R_coeff: 0.1}, fid_syst R_form linear; one
  coefficient per redshift, 49 -> 38 sampled). Exact: conditional best fit plugged into the sampled-linear likelihood
  reproduces its chi2 to 5e-13. New baseline, CMA-ES best of 3 (common covariance): sampled exponential 788.60;
  sampled linear 787.89 (Delta2_star 0.4287, n_star -2.2964); marginalized: profile objective 788.46 = data chi2
  787.89 + prior 0.56 (0.4278, -2.2953); marginal posterior maximum -2 ln L_marg 908.61 (ln det F ~ 120), data chi2
  there 787.91 (0.4288, -2.2971). Same chi2 and star values (< 0.05 sigma); linear form 0.7 better than exponential.
  Second basin in both (n_star -2.18, +2.0). cup1d minimizer with marginalization: L-BFGS-B on -ln P_marg (fixed:
  `run_minimizer` tested a missing attribute and would have run least squares on profile residuals; exact Hessian now
  of the marginal posterior), 908.68 (stops short, #29). Exact Hessian at the CMA-ES minimum has 2 negative eigenvalues
  (hull-edge constrained minimum), as the sampled fits ("not locally convex").
- All-metals-one-node chain (hires_forestmpg7a_base2_metals1.yaml, job 63561512, 100k steps, NOT converged: steps/tau
  32.7): Delta2_star 0.440 +- 0.038, n_star -2.334 +- 0.039 (blinded); n_star tail too (5.2% above -2.25 vs 13% in the
  baseline, 1.3% in the 4-node chain_2): the tail comes with the 5th tau_eff node, the metal nodes only change its
  weight. Figure `$SCRATCH/emulator_eval/minimizer_study/chains/star_base2_metals1.png`.
- kF_filt_kms_1 (z 2.73) sits on its lower prior edge in the old 4-node chain_2 (31% of samples within 2%); with the
  5th tau_eff node (new baseline, all-metals-1) it leaves the edge (cube median 0.27). Page
  docs/reports/2026-12-20_chain_baseline_variants.html.
- 4-node IGM + all metals 1 node + R_coeff marginalized (configs/hires/hires_forestmpg7a_igm4_metals1_rmarg.yaml, 34
  sampled, own emulator covariance), CMA-ES 3 runs, none converged at 300k evaluations: -2 ln L_marg 944.70 / 947.42 /
  951.71, data chi2 at the conditional best fit 822.56 / 825.24 / 829.54; best Delta2_star 0.385, n_star -2.371 (blinded).
  Own-covariance comparison: cup1d minimizer new baseline 804.92, all metals 1 node 820.65. Chain job 63565068.
- 4-node IGM + all metals 1 node + R_coeff marginalized chain (job 63565068, 34 sampled): converged (steps/tau 115,
  acceptance 0.08, tau(ns) 763, 18 min on GPU). Delta2_star 0.436 +- 0.032, n_star -2.351 +- 0.021 (blinded), no n_star
  tail (0.2% above -2.25). The tail of the 5-node chains comes with the 5th tau_eff node. kF_filt_kms_1 back on its
  lower prior edge (27%). Fit probability (data chi2 822.56 at the conditional best fit, dof 757): 4.9%.
- DECISION (user, 2026-12-20): new DR1+hires baseline = forest_mpg7a, IGM 4,4,4,4,4 (geometric nodes), all 8 metal
  families with one node, 4 HCD amplitudes, R_coeff one per redshift marginalized analytically (linear form, prior
  sigma 0.1, JAX): configs/hires/hires_forestmpg7a_igm4_metals1_rmarg.yaml, chain forest_mpg7a_igm4_metals1_rmarg/chain_1.
- Chain length (job 63565068): the chain stops on the convergence check, not on a fixed step count. The check measures
  steps/tau on the SECOND HALF of the chain (target 50) and needs tau to change by < 5% between checks (every 10k
  steps); the reported diagnostic counts the whole kept chain, so it comes out ~2x the target (115). Here the binding
  condition was the tau stability: steps/tau passed 50 at 70k steps, tau changed 10.8%, 6.4%, then 4.1% at 90k. tau
  estimates grow with chain length (289 at 10k, 524 at 40k, 709 at 90k, 763 on the final kept chain).
- Convergence check changed (user, 2026-12-20): steps/tau measured on the chain kept after the adaptive burn-in (3 tau of
  the second half, >= n_burn_in, <= half), tau rtol 0.1 (was second half, 0.05); n_steps default 75000 (was 100000).
  Replay on the baseline chain (job 63565068): stops at 40k steps (kept-chain tau 608, steps/tau 63) instead of 90k;
  against the final tau 764 that chain has 38.4k/764 = 50 steps/tau, at the target with no margin.
- New baseline, UNBLINDED: Delta2_star 0.388 +- 0.032, n_star -2.367 +- 0.021 (r -0.07); Planck 2018 0.350 +- 0.012,
  -2.301 +- 0.004: 1.1 sigma and 3.1 sigma (1D); previous baseline chain_2 0.402, -2.352. Figure
  $SCRATCH/emulator_eval/chains_baseline/star_literature_new_baseline.png (star_minima_literature.py --chains).
- Mocks and forecasts never carried a resolution truth (fixed 2026-12-20): `apply_observation_model` applied R_coeff
  only when like_params named it, and mock/forecast generation passes none (`theory.get_p1d_kms` passed `{}`), so
  `true_syst` was ignored (harmless until now: every truth had R = 0). Now a call without like_params uses the model's
  own coefficients, and synthetic data sets outside the resolution labels (hires) get no correction
  (`p1ds/factory.py`, `_NoResolution`). Check: base3 forecast, best fit recovers the 11 true R_coeff to < 0.001.
- Baseline (base3) forecast and mocks: configs from scripts/validation/baseline_mocks/make_configs.py (truth of
  contaminants and R_coeff = baseline DR1+hires best fit; R_coeff the conditional best fit, linear). Forecast
  minimizer: Delta2_star 0.3479 (truth 0.3466), n_star -2.2972 (truth -2.2968); data chi2 at the truth point 25.7
  (truth IGM histories not representable with 4 nodes), at the best fit 0.005.
- base3 mock minimizers (cup1d minimizer, 2026-12-20), best fit - truth in units of the baseline data posterior sigma
  (0.032, 0.021): forecast +0.04/-0.02; mpg_central -0.8/-0.2; mpg_seed -0.5/-0.2; mpg_reio -2.2/+2.6; nyx_central
  -0.6/-0.3; nyx_seed +3.3/+1.0; nyx_cgan_base +2.3/+2.4; nyx_cgan_val +1.0/+1.1; sherwood -3.2/+1.5; accel2 +3.7/+2.0
  (Delta2_star/n_star). Chains jobs 63568173-63568207 ($SCRATCH/baseline_mocks/jobs.txt).
- base3 mock chains (first 10, 2026-12-20) all stopped at the 75k-step cap (~15 min on GPU): steps/tau 35.5-51.8,
  tau 1300-2000 steps (ns, HCD_damp1, tau_eff_1), 2-3x the data chain (760), and still growing at 70k (nyx_central:
  629, 974, 1302, 1514, 1692, 1817, 1939 at 10k..70k). Mocks need ~100-120k steps at the target 50.
- base3 validation (2026-12-21; chains at the 75k cap, steps/tau 35-52 for mocks). Forecast: Delta2_star -0.10, n_star
  +0.05 sigma; sigma 0.0395 / 0.0314 (forest_mpg_gp forecast 0.0432 / 0.0381). Mocks in forecast sigma: mpg_central
  -0.14/-0.05, mpg_seed +0.16/-0.01, mpg_reio -0.82/+0.75, mpg_neutrinos -0.17/+0.03, mpg_running -0.44/+0.14,
  mpg_curved -0.06/0.00, mpg_growth -0.20/-0.01, nyx_central -0.10/-0.21, nyx_seed +1.94/+0.38, nyx_avg +0.94/-0.14,
  nyx_cgan_base +0.84/+1.17, nyx_cgan_val +0.47/+0.81, sherwood -2.00/+1.26, accel2 +1.47/+0.73 (10 of 14 within 1).
  Data, UNBLINDED: DR1+hires 0.388 +- 0.032, -2.367 +- 0.021 (chi2 822.6/757, 4.9%); DR1 only 0.391 +- 0.054,
  -2.360 +- 0.039 (702.7/636, 3.4%; not converged, steps/tau 20.7); DR1 paper 0.379 +- 0.032, -2.309 +- 0.019.
  The forecast sigma(n_star) is 1.5x the data posterior width with the same model. Pages
  docs/reports/2026-12-21_base3_{forecast,mocks,data}.html (builder page_base3_validation.py).
- base3 best fit vs posterior (2026-12-21, UNBLINDED; best fits corrected 2026-12-22, the offsets had been
  subtracted twice): DR1+hires best fit Delta2_star 0.337, n_star -2.388 (data chi2
  822.56, R_coeff at its conditional best fit) vs posterior 0.388 +- 0.032, -2.367 +- 0.021; DR1 only 0.382, -2.338 vs
  0.391 +- 0.054, -2.360 +- 0.039. Not a minimizer failure: the DR1+hires chain's -2 ln P median is 30.5 above the
  minimizer (chi2_34 median 33.3) and its lowest sample 8 above. The peak sits on lower prior edges (kF_filt_kms_1,
  kF_kms_3, HCD_damp2/3 off): a projection effect. Best-fit figures under analytic marginalization:
  scripts/validation/baseline_mocks/best_fit_marg.py (same model without marginalization at R = marg_best; its chi2
  equals chi2_profile).
- base3 on DR1 alone with lace_mpg instead of forest_mpg7a (2026-12-21, job 63596054, converged steps/tau 52.3, 30
  sampled + 11 marginalized), UNBLINDED: Delta2_star 0.443 +- 0.053, n_star -2.316 +- 0.032 (forest_mpg7a: 0.388 +-
  0.054, -2.350 +- 0.039; DR1 paper: 0.379 +- 0.032, -2.309 +- 0.019). Best-fit data chi2 692.6 / 640 (7.3%) vs
  702.7 / 636 with forest_mpg7a. On DR1 alone the lower n_star of base3 comes mostly with forest_mpg7a (~1 sigma).
  Posterior numbers on the base3 pages now from derived.npz (kept chain).

## 2026-12-22: DR1 lace_mpg posterior against the paper; what the hull extension does (UNBLINDED)

Stored chains reweighted to other hulls (exact: a hard prior only removes samples; no new chain). Scripts and logs:
`$SCRATCH/likelihood_review_20261222/` (`j_ladder.py`, `l_bands.py`, `m_window.py`). Un-extended = `hull_extend: null`,
which also narrows the flat As and ns box to the training range.

| DR1 chain | stored D2* / n* | un-extended D2* / n* | samples kept |
|---|---|---|---|
| lace_mpg, log HCD (paper model but for the hull) | 0.456 +- 0.037 / -2.334 +- 0.027 | 0.423 +- 0.033 / -2.308 +- 0.020 | 12% |
| lace_mpg, square amplitudes | 0.449 +- 0.045 / -2.306 +- 0.032 | 0.425 +- 0.034 / -2.300 +- 0.019 | 38% |
| lace_mpg, soft floor, 2 HCD nodes | 0.466 +- 0.042 / -2.326 +- 0.029 | 0.428 +- 0.035 / -2.302 +- 0.019 | 18% |
| lace_mpg, soft floor, 1 HCD node | 0.456 +- 0.049 / -2.295 +- 0.034 | 0.426 +- 0.038 / -2.295 +- 0.020 | 34% |
| lace_mpg, base3 | 0.443 +- 0.053 / -2.316 +- 0.032 | 0.411 +- 0.038 / -2.302 +- 0.021 | 33% |
| forest_mpg7a, base3 | 0.388 +- 0.054 / -2.351 +- 0.038 | 0.355 +- 0.042 / -2.313 +- 0.022 | 16% |
| DR1 paper | 0.379 +- 0.032 / -2.309 +- 0.019 | | |

- The extension raises D2* by 0.02-0.04 and widens n* by 1.6 (lace_mpg). Without it n* and both widths equal the paper's.
- Emulator step on DR1: lace_mpg -> forest_mpg7a lowers n* by 0.034 with the extension, 0.011 (0.5 sigma) without: most
  of the "mpg7a lowers n* by 1 sigma" is the n_p extension. D2* drops by 0.055 either way.
- Left over: D2* 0.423 against the paper's 0.379 with the same model. Not blinding (paper code blinds once, subtracts
  once; blinding-free quantities differ too: gamma(3.4), mean flux(3.4) 2 sigma, LLS amplitude 0.16 against 0.25). Not chain
  length alone (steps 1500-3500 of today's chain already give 0.452). The paper fit had no hull (problem #34): to test.
- lace_mpg best fits are all 0.398-0.406 / -2.307 to -2.321: the posterior moves, the minimum does not.

Emulator covariance and the Arinyo misfit: `l1O_cov_forest_mpg7a.npy` is emulator against Arinyo fit, so the error of
the Arinyo form is NOT in it (nor for forest_mpg_gp). RMS in % at k 0.09-1 / 1-3 / 3-5.5 per Mpc: emulator/fit 0.64 / 0.66 /
0.83, fit/simulation 1.14 / 0.59 / 0.71, emulator/simulation 1.30 / 0.88 / 1.09 = quadrature sum; pooled correlation of the two
errors <= 0.01. So keep two separate terms. fit/simulation includes the cosmic variance of the box: remove it with paired
seeds before using it as a model error.

Unblinding rule: `Fitter.best_fit_star(blinded=False)` or `like.blind.unblind`, never by hand. Theory values are true.

Decisions (user, 2026-12-22): n_p extrapolation waits for the new emulator; resolution prior kept (R per redshift bin
independent, it is an error per wavelength; sigma 0.1 -> 0.03 moves D2* by < 0.2 sigma); wait for Naim on HIRES.

## 2026-12-22: emulator covariance = leave-one-out + smooth Arinyo misfit and bias; baseline without hull

Covariance = sum of named terms (`forestflow.emulator.error_terms`, file `error_terms_<label>.npz` written by
`scripts/training_emulators/error_terms.py <label>`, YAML `emu_cov_terms`; null = leave-one-out alone, as before).
**Baseline (user): emulator + arinyo_scatter + arinyo_bias.** RMS in % for forest_mpg7a at k 0.09-1 / 1-3 / 3-5.5 per Mpc:

| Term | k 0.09-1 | 1-3 | 3-5.5 | in the baseline |
|---|---|---|---|---|
| emulator (leave-one-out, against the fits) | 0.65 | 0.66 | 0.84 | yes |
| arinyo_scatter (fit/simulation, box to box, smoothed) | 0.17 | 0.19 | 0.60 | yes |
| arinyo_bias (fit/simulation, common, smooth size) | 0.15 | 0.10 | 0.30 | yes |
| baseline sum | 0.69 | 0.70 | 1.07 | |
| cosmic_variance (mpg_seed against mpg_central phases) | 0.24 | 0.15 | 0.28 | no |

- Smoothing of arinyo_scatter: raw, it has peaks (0.29 / 0.30 / 0.57%). A degree-5 polynomial in k per box and redshift leaves
  residuals uncorrelated between k bins (-0.13) but shared by neighbouring redshifts (0.68): band-power noise of the box
  modes. The variance of the smooth part still dips where the misfit of every box changes sign, so it is replaced by
  exp(polynomial, degree 2 in z and 3 in k), keeping the measured correlations.
- The MPG boxes share their phases: the mean fit/simulation pattern follows mpg_central (r = 1.00 / 0.98 / 0.90), not
  mpg_seed (0.28 / 0.07 / 0.74). Most of the 1.14% at low k is one noise realization, not an error of the form.
- Mean leave-one-out error: consistent with zero (0.77 of its uncertainty), no bias term.
- arinyo_bias: b b^T vanishes where b changes sign, so the term is e e' exp(-dk^2/2Lk^2 - dz^2/2Lz^2), with e the smooth envelope of
  |b|, Lk 0.6 per Mpc (the measured autocorrelation of b) and Lz 1.0 (chosen: the measured one is noisy). Never subtracted from
  the prediction.
- Effect at the best fit (no hull): none; with and without arinyo_bias D2* 0.2657 / 0.2658, n* -2.2883 / -2.2885. The +0.2 sigma in n*
  quoted for the first version (b b^T, base3 samples reweighted) does not apply to this form.

Decision (user): baseline without training hull, flat priors only (`DR1hires_A_mpg7a.yaml`): As 0.95-3.6e-9, ns 0.84-1.10
(the box of the extended hull), IGM and contaminant priors unchanged. The JAX backend now accepts `use_hull: false` for the
emulators. Distance from the hull stays a diagnostic. Why:

**First fit without hull (UNBLINDED, `$SCRATCH/out_DESI_DR1/DR1hires_A_mpg7a/chain_1`): the priors alone do not hold it.** `-2 ln P` includes
the marginalization terms.

| Minimum | data chi2 | -2 ln P | D2* | n* | parameters at a prior edge |
|---|---|---|---|---|---|
| lowest (starts: lace_mpg IC, 2 of 5 base3 samples) | 818.60 | 940.33 | 0.266 | -2.288 | 8 |
| second (starts: base3 best fit, 3 of 5 base3 samples) | 826.91 | 948.69 | 0.304 | -2.343 | 7 |
| base3 best fit, not refitted | 833.31 | 955.07 | 0.337 | -2.388 | |

- Exact-Hessian errors at the lowest one with the edge parameters fixed (too small): 0.025 / 0.012.
- It sits at gamma 1.97 at z = 2 (training maximum 1.82), kF_filt nodes 0 and 1 at the lower edge, sigT and kF at the upper edge at
  z 4.2, kF_filt/kF from 0.8 at z = 2 to above 2 at z = 4.5. Distance from the 6D hull 1.7-2.5 (1 = on it); the base3 best fit is at 2.0-2.9.
- IGM priors: one range per history from the largest deviation of any simulation at any redshift, +5%, for every node. kF_filt follows
  the same rule as the others, but its range (0.72-2.51) comes from z = 4.5 (mpg_1: 2.39); at z = 2.75 the simulations span 0.84-1.31.

Hull ignoring redshift, un-extended 2D projections (gauge: 1 = on it; `$SCRATCH/emu_error_terms/igmhull.py`, `zfree.py`):
- IGM inputs only: lowest no-hull fit up to 2.4 (kF_filt/kF 0.77-0.97 at z <= 2.5; training 1.03-2.57); base3 best fit up to 1.3; base3
  posterior inside at every z with 5% margin 36%, and that subset has D2* 0.394 +- 0.033, n* -2.362 +- 0.021 (all: 0.389 +- 0.032, -2.364 +- 0.021).
- All 7 inputs: 2% inside; the pairs that exclude it are those with n_p. A hull with n_p acts as a prior on n*.
- Leave-one-out error against distance (Spearman): mean distance to the 5 nearest training points 0.57, ellipsoid 0.44, 2D hull 0.41.

Hull (6 inputs, without kF_filt). The six-dimensional hull is 18% of the volume the 15 2D projections accept.
- Not well estimated: each simulation against the hull of the other 29: 67% of the snapshots are inside in 2D, 34% in 6D.
- Leaving it costs accuracy gradually. Leave-one-out error (%) inside 6D / outside 6D but inside 2D / outside 2D:
  0.28 / 0.62 / 0.88, 0.26 / 0.67 / 0.89, 0.52 / 0.73 / 1.14 (same k bands). No cliff.
- Posterior samples inside at all redshifts, un-extended hull with 5% margin, 2D / 6D: lace_mpg DR1 base3 44% / 0.1%,
  forest_mpg7a DR1 22% / 0.2%, DR1+hires 6% / 0%. A hard 6D cut would reject almost everything.
- Speed is not a reason for 2D: 46487 facets, 24 ms for 64 walkers x 11 z on the login CPU (not timed on GPU).

## 2026-12-23: dependence of the pressure emulators on Delta2_p, n_p, and extrapolation in them

`scripts/validation/cosmology_extrapolation/extrapolate.py` (forest_mpg7p_ratio / u0 / kfilt; GP refitted without the boxes under test,
bundle hyperparameters; RMS of P1D in % at k 1-3 per Mpc).

- The total response is small, the emulated part is not: a step 0.05 in n_p changes P1D by 3.4%, the sum of 15% from the linear power
  (exact) and -12% from the Arinyo coefficients (emulated). Step 0.2 in ln Delta2_p: 2.8% = 27% - 25%.
- The slope outside is set by the kernel, not by simulations: the n_p correlation lengths are 55 / 62 / 103 training sd. It still changes
  by 1.1-1.3% per 0.05 step when moved 0.05 below the training points, and by 2.0-2.5% when moved 0.10.
- Real extrapolation test, 6 boxes with the lowest n_p left out (they reach 0.020 beyond the others): error 0.96 / 0.85 / 1.40%, against
  0.51 / 0.41 / 0.37% for the same boxes left out one at a time. 6 middle boxes: 0.37 / 0.61 / 0.39%. Highest n_p: 2.1 / 1.9 / 2.0%. Highest
  Delta2_p: 1.4 / 2.3 / 2.0%, and 3-9% at k 3-5.5.
- So similar derivatives in and out do not show that the emulator extrapolates. The suite can test 0.02 in n_p, not the 0.08 of the old hull_extend.
