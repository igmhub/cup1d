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

## Caveats and next

- ACCEL2 is a grid code; MP-Gadget is SPH, whose resolution follows the gas, so these ratios
  are not the LaCE resolution error. They say the effect can be large at k > 1/Mpc.
- Native mean flux: to separate resolution from mean flux, the ratios need each snapshot's
  mean flux (or flux skewers rescaled to a common one). Ask for them.
- LaCE boxes are smaller (45.6 Mpc/h) than the smallest here: the box trend (+1–2%) is to be
  extrapolated, with its dependence on the resolution.
