# ForestFlow Arinyo GP with 7 inputs (filtering scale)

Study that chose the replacement of `forest_mpg_gp`. Scripts are copies of the working versions in
`$SCRATCH/ff_small_scales/{gp,gp2,reio}`; they read and write caches there (`gp2/cache.npz`, `gp2/cache_p3d.npz`,
`reio/kfilt*.npy`, `gp2/res_*.npz`) and figures in `~/claude_figures/`.

## Chosen emulator
- Targets: Arinyo coefficients from the joint-z fit (kmax_3d 4.5, kmax_1d 6; z-polynomial degrees 5,5,4,3,3,3,3,1).
- GP: one ARD Matern-5/2 kernel shared by the 8 standardized coefficients, zero mean.
- Hyperparameters (7 length scales + nugget): grouped leave-one-simulation-out error on ln P1D (k 1-5.5 /Mpc),
  linearized with the exact Jacobian (`study.py loop_2.5`). Adding the P3D error to the objective does not help.
- Inputs: Delta2_p, n_p, mF, sigT, gamma, measured kF, and ln kF_filt: the filtering wavenumber (Gnedin & Hui)
  from the T0(z) history, T0 linear in z between snapshots, held at T0(4.5) above z = 4.5, one common z_r = 15
  for every simulation (no z_rei parameter in inference; mu = 0.59 cancels after standardization).

## Results (rms of emulator / coefficient fit - 1, %; L1O = per-simulation median / 84th pct / max)

| | current forest_mpg_gp | 7-input GP (z_r = 15) |
|---|---|---|
| P1D L1O k 1-3 | 0.89 / 2.38 / 11.4 | 0.42 / 0.99 / 1.8 |
| P1D L1O k 3-5.5 | 1.25 / 2.96 / 11.7 | 0.60 / 1.11 / 3.1 |
| P3D L1O mu < 0.5 | 1.13 / 1.70 / 9.3 | 0.52 / 1.12 / 2.4 |
| P3D L1O mu > 0.5 | 1.01 / 2.26 / 8.8 | 0.42 / 0.97 / 1.9 |
| mpg_seed P1D k 3-5.5 | 0.26 | 0.19 |
| mpg_reio P1D k 1-3 / 3-5.5 | 2.51 / 6.68 | 1.02 / 1.43 |

Other findings: without the measured kF the emulator fails at low z; kF_filt replacing kF is worse; each
simulation's own z_rei gives a smaller worst case (1.8) but needs mpg_reio's T0 above z = 4.5 (not available);
T0 held constant above 4.5 beats linear extrapolation and a ramp from 2e4 K; derivatives are smooth along rays
from the training centre (no roughness penalty needed). Integral precision: 8 Gauss-Legendre nodes per redshift
between z and 4.5 (closed form above) give 1e-12 relative error on kF_filt (`reio/kfilt_precision.py`).

Main scripts: `gp2/prep.py`, `gp2/prep_p3d.py` (caches), `gp2/study.py` (training + evaluation; env options in
the file), `gp2/report.py`, `gp2/fig_old_new.py` (old vs new figures), `reio/kfilt_common.py` (common z_r),
`reio/check7.py` (derivatives, edge simulations, rays), `reio/reio_puchwein.py` (mpg_reio with the Puchwein+19
T0 history).
