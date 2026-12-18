# Plan: P1D fit with the Arinyo model directly (no emulator)

Status (2026-12-18): phases 1, 2, 3.1-3.2, 3.4 and 4.1 done (minimizers and smoke tests; no chains); phase 0, 3.3, 4.2
open. Decisions taken: 1 (power laws for b_delta, b_eta, two nodes for the rest, configurable), 2 (fixed Turner+24 fit),
3 (2x the training range). Results: `scripts/validation/arinyo_direct/README.md`, lessons_learned 2026-12-18,
report `docs/reports/2026-12-18_arinyo_direct.html`.
Second stage (same day, user): 4 nodes per coefficient, very wide priors (Arinyo, As, ns), no emulator covariance;
minimizer node scans done (lessons_learned). Next: start from the forest_mpg best fit, refit, then the chain.

## Goal

Fit the DR1 and DR1+hires P1D with the Arinyo P3D model, projected to P1D, with the 8 Arinyo coefficients
(bias, bias_eta, q1, q2, kvav, av, bv, kp) as free redshift histories instead of the IGM parameters
(tau_eff, sigT, gamma, kF) mapped through the forest_mpg GP. Then compare the two fits:

- cosmology: Delta2_star, n_star;
- Arinyo coefficients and the large-scale biases b_delta, b_eta: **fitted** in the direct fit, **derived**
  (GP evaluated at every sample) in the emulator fit;
- where the direct-fit posterior sits relative to the Arinyo values of the training simulations.

Question to answer: **does the data want Arinyo coefficients outside what the MP-Gadget training set covers?**
If the direct fit agrees with the emulator fit and stays inside the training Arinyo range, a larger training
range buys nothing. If it leaves that range, or the emulator fit sits at hull walls the direct fit does not
see, the training range (or the hull) is limiting us.

Motivation from 2026-12-18: the forest_mpg DR1+hires chain sits at the training edges. n_p is at or below the
training minimum (58-83% of samples per z are outside the un-extended hull), and gamma_0, gamma_1 stop at a
hull wall near 1.2. Its Delta2_star posterior has a second, low-gamma_1 branch that agrees with lace_mpg.

## What the direct fit can and cannot constrain

- The Arinyo P3D is b^2 (1 + beta mu^2)^2 P_lin(k) D_NL(k, mu). P_lin carries the cosmology (As, ns via the
  primordial scaling already in `numerics/projection.py`). D_NL uses Delta^2_lin(k) through q1, q2.
- bias^2 x As is degenerate at linear order. Delta2_star will be constrained only through the shape of
  P_lin, D_NL and the growth rate f in beta = b_eta f / b. **Expect a much weaker Delta2_star than with the
  emulator; n_star should survive.** That is still informative: the emulator's Delta2_star comes from the
  IGM-to-Arinyo mapping the simulations learned, the direct fit's from P1D alone.
- Option to test: an external prior on b_delta, b_eta from Lya BAO (DR1/DR2 fits, `forestflow.priors.loaders`)
  breaks bias-As. Comparison only, not baseline.

## Steps

### Phase 0: ForestFlow-only checks (no cup1d; the user's requests)

0.1 Arinyo fits vs simulation P1D and P3D, per snapshot, as a function of k up to 8/Mpc. Fit range:
    `fit_pflux.py` uses kmax_1d 6/Mpc, kmax_3d 4.5/Mpc. The DR1+hires data reach 4.4/Mpc (z=2.2) to 5.4/Mpc
    (z=4.2). Known (lessons 2026-12-10): above ~0.065 s/km the projection falls 5-20% below the measured P1D.
    Measure the residual in the data range, especially the last 20% before kmax_1d.
0.2 Refit a subset of snapshots with kmax_1d 8 and kmax_3d 6/Mpc (and kmax_1d 5) and compare the P1D in the
    data range. This checks whether fitting further in k changes the small-scale P1D where we use it.
0.3 Emulator vs fits: leave-one-out GP (`data/gp_emulators/l1O_mpg_*.pkl`) against the Arinyo fits, P1D
    ratio up to the data kmax, per z and per box. Partly in `scripts/validation/mock_failures/emulator_small_scales.py`.
0.4 Training Arinyo range: `GadgetArchive3D.get_arinyo_summary` gives the min/max/percentiles per z. These
    become the reference region for the comparison (and the flat priors of phase 2).
Outputs: `scripts/validation/forestflow_small_scales/` (README with numbers). The archive already loads from
LaCE's single-file cache (1.2 s; 4.3 s with the fits), so no new cache is needed.

### Phase 1: derived Arinyo coefficients in the emulator chains (cheap, independent)

1.1 The JAX forward model already returns `arinyo` (n_batch, n_z, 8). Save it per sample, at the data
    redshifts, as derived quantities (beside Delta2_star, n_star in `derived.npz`), plus b_delta and
    b_eta = bias_eta, beta = b_eta f / b at z = 2.33.
1.2 Post-process the existing chains (DR1 / DR1+hires forest_mpg chain_3) without resampling: evaluate the GP at
    thinned samples. Figures: Arinyo histories with the training range band; the two gamma_1 branches separately.
    This alone may show whether the emulator fit asks for Arinyo values outside the training set.

### Phase 2: the direct model in cup1d

2.1 Arinyo histories: a `CoefficientHistories` subclass (`cup1d/models/history.py`), like the IGM and contaminant
    families. Per coefficient: ztype (`interp_lin` in z nodes, or power law in (1+z)), number of nodes, otype
    (`lin` or `exp` for the positive ones). Suggested start: bias, bias_eta as power laws (2 parameters each);
    q1, q2, kvav, av, bv, kp with 2 nodes each (16 parameters total, close to the 16 IGM parameters).
2.2 Emulator label `arinyo_direct` in `emulator/factory.py`: no GP, no training hull, no IGM inputs. The forward
    model (`numerics/projection.py`, `projected`) takes `arinyo` from the histories instead of
    `evaluate_numerical`. The rest (primordial scaling, D_NL, P3D terms, k-mu projection, observation model,
    rebinning) stays. The NumPy path (`theory.get_p1d_kms`): use the same histories with `ArinyoModel.P1D_Mpc`,
    for the parity test only.
2.3 Mean flux: the Arinyo P1D needs no mF, but the metal contaminants do (`get_contamination(z, k, mF, ...)`).
    Default proposal: fix mF(z) to the fiducial (Turner+24) history; check with the emulator-fit mF.
2.4 Configuration: `fid_igm` is replaced by `fid_arinyo` (nodes, ztype, otype, priors) when the emulator is
    `arinyo_direct`; declared in the defaults, checked by the option registry; the IGM priors and the hull are
    off. The cosmology prior box as now (As, ns).
2.5 Priors: flat, from the training Arinyo range (phase 0.4) widened by a factor (e.g. 2x the range), so the
    data can leave the training range and we can see it. Alternative: the DESI DR1 Arinyo priors
    (`forestflow.priors.get_arinyo_priors`). Those come from the emulator fit itself, so they are not suitable here.
2.6 Tests: JAX vs NumPy chi2 for one point; gradient finite; the forward model with the arinyo of the GP at an
    emulator point reproduces the forest_mpg P1D exactly.

### Phase 3: validation on synthetic data

3.1 Arinyo-exact forecast: data = direct model at the Arinyo fits of mpg_central (no noise). Fit recovers truth;
    chi2 at truth = 0.
3.2 Emulator forecast: data = forest_mpg at the DR1 best fit. The direct fit must find the GP's Arinyo values and
    the same cosmology (within its wider errors).
3.3 A simulation mock (mpg_central or a Nyx box) for both fits.
3.4 Minimizer with the exact Hessian; check degeneracies (bias-As) and how many redshift nodes the data support.

### Phase 4: data

4.1 Minimizers DR1 and DR1+hires (CPU); smoke test of the sampler on the login node (JAX backend).
4.2 Chains (GPU; approval): DR1+hires direct, DR1 direct.
4.3 Comparison page: Delta2_star-n_star (blinded) for emulator vs direct; Arinyo histories, direct (fitted) vs
    emulator (derived) vs training range; b_delta, b_eta vs Lya BAO; chi2 of both fits.

## Decision criteria

- The direct-fit Arinyo histories are inside the training range and the emulator-derived ones agree: the training
  range is enough. Look elsewhere (the emulator's mapping, contaminants) for the projection effects.
- The direct fit leaves the training range where the data constrain it, or prefers values the emulator fit
  reaches only at hull walls: extend the training (new simulations or a wider IGM rescaling), or a different
  hull policy.
- n_star differs between the fits beyond the errors: the emulator's IGM-to-Arinyo mapping drives n_star. Find
  which coefficient causes it.

## Open decisions (to agree before implementation)

1. Redshift parametrization of the 8 coefficients (power laws vs nodes; how many nodes).
2. Mean flux for the contaminants: fixed fiducial, or free tau_eff (unconstrained by the Arinyo P1D except
   through the metals).
3. Prior width relative to the training range.
4. kmax: the Arinyo model is known to fall 5-20% low above ~0.065 s/km (outside the DR1 range, inside hires).
   Keep kmax_ikms 0.07 or cut the hires data to where phase 0 shows the model is good.
5. Whether to add the Lya BAO bias prior as a variant.
