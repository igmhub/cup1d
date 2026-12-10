# DR1-paper mock validation, rerun (2026-12-10)

Goal: recover the DR1 paper result (lace_mpg recovers the truth on noiseless DR1 mocks), then
run the same setup with forest_mpg_gp. Configs: `make_configs.py` ->
`configs/mocks/<sim>/DESIY1_QMLE3_{lace_mpg,forest_mpg_gp}_paper.yaml`; outputs and logs in
`$SCRATCH/paper_mocks/` (minimizer from the truth, `refit_with_cv.py --start_truth`).

## Paper targets
The paper chains (`data/out_DESI_DR1/DESIY1_QMLE3/sim_*/CH24_mpgcen_gpr/chain_*`) are empty
(emptied around 2026-05-10). The posterior summaries survive in `data/zenodo/fig_10a.npy`
(CH24_mpgcen_gpr = lace_mpg, DESI DR1 QMLE3, noiseless; nyx_seed was not in the paper):

| mock | chi2 | Delta2_star (16/50/84) | shift | n_star (16/50/84) | shift |
|---|---|---|---|---|---|
| mpg_central | 1.16 (678 pts) | 0.3258 / 0.3616 / 0.4028 | +0.39 sigma | -2.3098 / -2.2941 / -2.2727 | +0.15 sigma |
| mpg_seed | 1.43 (678) | 0.3534 / 0.3910 / 0.4407 | +1.02 | -2.2971 / -2.2773 / -2.2485 | +0.80 |
| nyx_central (lyssa) | 3.26 (681) | 0.3330 / 0.3641 / 0.3978 | +0.12 | -2.3319 / -2.3170 / -2.3006 | -1.18 |
| sherwood | 4.47 (670) | 0.3057 / 0.3436 / 0.3811 | | -2.3296 / -2.3119 / -2.2926 | |

Shifts in each posterior's own sigma; truths 0.34664 / -2.29683 (MPG), 0.36019 / -2.29851 (Nyx).
The paper's n_star widths (0.016-0.024) are about half the current DR1-only widths (0.044).
The paper values are posterior medians (and Fig. 10a 2D contours: Delta(Delta2_star) and Delta n_star
strongly correlated, 68% regions about +-0.05 x +-0.03); the reruns here are minimizer best fits, so
projection effects of order the minimum-to-median difference are expected (e.g. mpg_seed: paper median
n_star +0.019 above the truth, rerun minimum +0.004).

## Results (2026-12-10; shifts Delta2_star / n_star in DR1 widths 0.0528 / 0.0436)
Paper setup: `*_paper.yaml`; mock-only: `DESIY1_QMLE3_*.yaml` (square amplitudes, null, hull
extension, no cosmic variance); production: `*_dr1cont.yaml` via `mocks_dr1cont/mock_table.sh ... dr1 [emulator]`.

| mock | lace paper | forest paper | lace mock-only | forest mock-only | lace production | forest production |
|---|---|---|---|---|---|---|
| mpg_central | -0.05 / -0.03 | -0.02 / -0.18 | -0.06 / -0.04 | -0.00 / -0.15 | -0.11 / -0.02 | -0.03 / -0.06 |
| mpg_seed | +0.03 / +0.06 | +0.06 / -0.04 | +0.05 / +0.05 | +0.05 / -0.05 | -0.02 / -0.00 | +0.08 / +0.06 |
| nyx_central | +0.23 / -0.85 | -0.09 / -1.02 | -0.06 / -0.87 | +0.03 / -0.98 | -0.59 / +0.43 | -1.67 / +0.41 |
| nyx_seed | +0.75 / +0.50 | -0.07 / +0.12 | +0.62 / +0.41 | -0.05 / +0.13 | +0.38 / -0.09 | -0.03 / +0.05 |

nyx_central forest production from six starts (`$SCRATCH/multistart`, `refit_with_cv.py --perturb`):
Delta2_star -0.71 to -0.95, chi2 1.75-2.43 (the run above: -1.67, chi2 1.24). IGM-only chi2 at the
true cosmology and contaminants: forest 16.4, lace_mpg 17.7. See docs/lessons_learned.md.
