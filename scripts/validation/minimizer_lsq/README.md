# Least-squares minimizer (2026-12-10)

`lsq_minimize.py` minimizes a cup1d fit with `scipy.optimize.least_squares` (trust region reflective):
chi2 as whitened residuals (Cholesky factor of the inverse covariance of each block, as
`Likelihood.log_like_rows`), plus one residual per Gaussian prior; finite-difference Jacobian. Points outside
the emulator training hull return residuals of 1e3 (a wall, as -log P = inf for Nelder-Mead); if the result
is still outside, a Nelder-Mead polish with the hull on starts from the accepted point closest to it on the
segment back to the start.

Starts: `results` (the minimum of a `minimizer_results.npy`, whose analysis is rebuilt with `--results`),
`true_igm` (true cosmology and contaminants, the simulation's own IGM histories, see
`cosmic_variance/igm_truth.py:start_at_true_igm`), `wrong_truth` (the same with mpg_central's IGM, the MPG
start before the fix of problem #23), `fiducial`.

`rerun_all.sh`: every box of the current-setup Mock table from its best minimum and from its own IGM,
outputs and `summary.json` in `$SCRATCH/minimizer_lsq/all/`.

## Results

- mpg_reio: Nelder-Mead 3.98 (best of two starts); least squares 1.30 from its own IGM (inside the hull),
  3.21 outside the hull without the wall, 6.45 against the wall from mpg_central's IGM.
- All boxes: chi2 lowered in 57 of 60, 25-80 s per fit. Minima from the two starts often differ by 1-3 sigma
  in Delta2_star at Delta chi2 < 1 (flat profile): see `docs/lessons_learned.md` and the Mock table report.
