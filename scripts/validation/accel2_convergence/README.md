# ACCEL2 frontier grid: resolution and box-size convergence of P1D

Question: how much do limited resolution and box size change P1D on the scales of DESI DR1
(k < 3.55/Mpc) and hires (k < 5.43/Mpc)? A first idea of the error from the LaCE (MP-Gadget)
training boxes (67.5 Mpc, 768^3 particles). Data: ACCEL2 P1D measured on six simulations
`l<box Mpc/h>_r<cell kpc/h>` in `/global/cfs/cdirs/desicollab/users/jjchaves/p1d/accel2/frontier_grid/`
(mean of the 3 axes; error = scatter of the per-axis ratio / sqrt(3)). Each simulation at its
own mean flux: no flux field or mean flux is stored, so the ratios cannot be taken at a common
mean flux.

- `accel2_grid.py`: reader and ratio on common log-k bins.
- `accel2_resolution.py` (notebook): same box, different cell: r50/r25 and r100/r25 (L160), r100/r50 (L320).
- `accel2_boxsize.py` (notebook): same cell, different box: L160/L320, L320/L640 (r100), L160/L320 (r50).
- `mean_flux_response.py`: d ln P1D / d ln F̄ (k, z) at fixed thermal state, from the mpg_central
  tau rescalings and from ForestFlow at the mpg_central inputs (writes `mean_flux_response.npz`,
  not committed). Both notebooks use it to put each pair at a common mean flux
  (`accel2_grid.match_mean_flux`: shift fitted on 0.1 < k < 0.5/Mpc).

All ACCEL2 runs use single-fluid initial conditions; we assume the IC effect does not depend
on resolution or box, so it cancels in these ratios.

## Results (2026-12-09)

**Box size: small and smooth.** P1D(smaller box) / P1D(larger box) − 1, mean over 0.5 < k < 5/Mpc:

| pair | z = 2.0 | 3.0 | 4.0 | 5.0 |
|---|---|---|---|---|
| L160/L320, r100 | +1.6% | +1.2% | +1.3% | +1.0% |
| L320/L640, r100 | +0.6% | +0.3% | +0.3% | — |
| L160/L320, r50 | +0.4% | +0.1% | +0.1% | 0.0% |

The excess rises with k (L160/L320 at r100: +2.0–2.5% at k = 3.5/Mpc) and roughly halves per
doubling of the box. At r50 it is 3–4× smaller than at r100, so box size and resolution are
not independent. The normalization does not depend on the box (same P1D amplitude at 1–2/Mpc).

**Resolution: large, and not converged at 25 kpc/h.** Same box, coarser / finer:

| pair | z | k = 1/Mpc | 2 | 3.5 | 5.4 |
|---|---|---|---|---|---|
| L160 r50/r25 | 2.0 | −8% | −13% | −17% | −21% |
| | 3.0 | −4% | −9% | −16% | −22% |
| | 4.0 | +1% | −7% | −18% | −30% |
| L160 r100/r25 | 3.0 | −10% | −25% | −44% | −61% |
| L320 r100/r50 | 3.0 | −7% | −19% | −35% | −52% |

Coarser cells suppress the small-scale power and change the low-k amplitude (by −15% to +20%
at k = 0.1/Mpc), which is the signature of a different mean flux (and thermal state) in each
run. A Richardson extrapolation from the three L160 resolutions gives convergence orders
q ≈ 0.5–1 (not the scheme's 2) and an r25 deficit of 15–30% at k = 2–5/Mpc for z ≤ 3,
unstable at z ≥ 4: the grid is far from converged, so these numbers are not a correction.

## At a common mean flux (2026-12-09)

**Mean-flux response.** d ln P1D / d ln F̄ ≈ −8.5 (z = 2), −2.9 (z = 3), −1.4 (z = 4), −1.0
(z = 4.5), flat in k to ~10% over 0.1–4/Mpc. mpg_central rescalings and ForestFlow agree to
a few % (ForestFlow off at z = 2.0, the edge of its training range). The Nyx pair native /
`rescale_Fbar_fiducial` of nyx_central has the same mean flux, so it gives no estimate.

**Resolution, at the mean flux of the finer run** (fitted F̄_coarse / F̄_fine − 1 in brackets):

| pair | z | k = 1/Mpc | 2 | 3.5 | 5.4 |
|---|---|---|---|---|---|
| L160 r50/r25 | 2.0 (+0.6%) | −4% | −9% | −13% | −16% |
| | 3.0 (−0.9%) | −6% | −12% | −18% | −25% |
| | 4.0 (−7%) | −8% | −16% | −26% | −37% |
| L160 r100/r25 | 3.0 (−1.1%) | −13% | −28% | −46% | −63% |
| L320 r100/r50 | 3.0 (−0.7%) | −9% | −20% | −36% | −53% |

The low-k offsets go away, and what is left is a smooth suppression growing with k and z.
Each halving of the cell size reduces it by only 1.5–2× (r100/r50 vs r50/r25), so ACCEL2 at
26 kpc/h is not converged at k ≳ 1/Mpc; the fitted mean-flux differences reach −7% (z = 4)
to −14% (z = 5) between r50 and r25.

**Box, at a common mean flux:** L320/L640 within ±0.4% below k = 3.5/Mpc (0.4–0.9% at
3.5/Mpc for z ≥ 3); L160/L320 at r50: +0.1–0.6% at k ≤ 3.5/Mpc (up to +1.3–1.5% at
z ≥ 4); at r100: +1.2–1.6% at k = 1/Mpc and +2–4% at 3.5/Mpc. The fitted mean-flux shifts
are ≤ 1.5%.

**Resolution of LaCE and Nyx by L / N:** LaCE 67.5 Mpc / 768 particles = 88 kpc (59 kpc/h),
between ACCEL2 r50 and r100; Nyx 120 Mpc / 4096 cells = 29 kpc (20 kpc/h), finer than l160_r25
(26 kpc/h). Boxes: LaCE 45 Mpc/h, Nyx 80 Mpc/h, accel2 (l160_r25) 159 Mpc/h.

## Caveats and next

- ACCEL2 is a grid code; MP-Gadget is SPH, whose resolution follows the gas, so these ratios
  are not the LaCE resolution error. They say the effect can be large at k > 1/Mpc.
- Mean flux: matched with the response, not measured; the snapshots' own mean flux would
  check the fitted shifts.
- LaCE boxes are smaller (45.6 Mpc/h) than the smallest here: the box trend (+1–2%) is to be
  extrapolated, with its dependence on the resolution.

## Parametric resolution correction, L160 r50/r25 (2026-12-10)

`accel2_resolution.py`, section "Parametric model", fits ln r50/r25 at the five snapshots
(z = 2.0, 2.6, 3.0, 4.0, 5.0; r50 has no z = 3.6) with one model in (k, z):
ln r = [large-scale term] − S(k, z) + T(k), S = L / (1 + exp(−B (ln k − ln k_t))) + C k²,
ln L, ln k_t, ln B, ln C quadratic in ln((1 + z) / 4), T a common zero-mean template for
k < 0.5/Mpc. Large-scale term, two readings of the files:

- case A (each run at its own mean flux): a x_z + b x_z² through the mean-flux response;
  residuals 0.2-0.3% rms for k > 0.3/Mpc (`accel2_resolution_model.png`).
- case B (both rescaled to the mean flux of the ACCEL2 paper, Eq. 5): an amplitude D(z),
  quadratic in ln(1 + z), part of the correction: P(r25)/P(r50) − 1 on large scales +4.5%
  (z = 2.0), −2.0% (2.6), −5.6% (3.0), −12.6% (4.0), −17.8% (5.0); residuals 0.15-0.32% rms
  (`accel2_resolution_caseB.png`).

At z ≥ 4 k_t runs to high k (power-law regime). The correction applied to the emulator is
exp(+S) (case A) or exp(D + S) (case B): `cup1d/theory/resolution_correction.py`
(`accel2_resolution_applied.png` shows the case-A model against the ratios). The test on
nyx_central is in `scripts/validation/resolution_correction/`: the correction makes the fit
worse, so it is not adopted.
