# Emulator evaluation pipeline

One command evaluates a ForestFlow emulator against the references (forest_mpg_gp, forest_mpg7) and writes the
per-idea results page (plan agreed 2026-12-19, `docs/next_steps.md`: one idea at a time, always against
forest_mpg_gp; if A or B beats it, try A+B). Login node only: CPU JAX, at most 3 minimizers at a time.

    python scripts/validation/emulator_eval/run_eval.py <label> [--steps accuracy derivatives rays minimizers report] \
        [--title "..."] [--idea "..."]

Outputs in `$SCRATCH/emulator_eval/<label>/`; minimizer results in the usual
`$SCRATCH/out_DESI_DR1/<data>/global_opt/emulator_eval/<label>[__covgp]/chain_N` (apart from the production chains; runs before 2026-12-19 evening wrote to `global_opt/<label>`); the page in
`docs/reports/<date>_emulator_<label>.html` (never committed). Every step can be re-run alone; `report` only reads,
so after a retrain: re-run the steps, then the report.

| step | script | what |
|---|---|---|
| accuracy | `accuracy.py` | P1D error against the joint Arinyo fit (not the noisy simulation P1D): leave-one-out from `ForestFlow/data/covariance/l1O_cov_<label>.npy`, mpg_seed and mpg_reio with the full emulator |
| extrapolation | `extrapolation.py` | held-out simulations (singles, and blocks of the 3 lowest/highest of every input and of ln(kF_filt/kF)), refitted with fixed hyperparameters (ForestFlow `forestflow/emulator/holdout.py`): P1D error against the distance outside the hull of the kept simulations |
| derivatives | `derivatives.py` | d ln P1D / d(input in training sd) at every snapshot: spread over the hypercube (universality), R^2 of the cosmology derivatives on the IGM inputs, offset of mpg_central |
| rays | `../emulator_rays/rays.py` | rays from the mpg_central IGM to posterior samples of the DR1+hires chains (forest_mpg7, forest_mpg_gp), out to t = 2; curvature score in `smoothness.json` |
| minimizers | `minimizers.py` | DR1+hires (own covariance and forest_mpg_gp's, `emu_cov_label`: the common-covariance chi2 decides) and the mpg_central, mpg_seed, mpg_reio dr1cont mocks |
| blob | `blob_profile.py` | samples of the forest_mpg_gp DR1+hires chain from both blobs: cosmology fixed, everything else re-minimized with each emulator (common covariance); does the second blob survive? (`reweight.py`: plain importance reweighting, fails: weights collapse) |
| report | `report.py` | HTML page with tables and figures for the label and the references |

- `common.py`: snapshot cache (`$SCRATCH/emulator_eval/snapshots.npz`; delete it to rebuild from the archive),
  emulator inputs (kF_filt_Mpc with the bundle's convention: common z_r = 15, or each simulation's own z_rei from
  `ForestFlow/data/mpg_reionization.csv`), Arinyo coefficients, P1D projection.
- `overlays/<label>.yaml`: model changes appended to every generated configuration (forest_mpg7a: `kF_filt_kms`
  in `igm_params`, 4 nodes).
- `check_sampled_filtering.py`: forest_mpg7a wiring (free parameters, hull inputs, NumPy vs JAX).
- `star_compare.py`: Delta2_star-n_star of DR1+hires chains with the DR1 Gaussian (and the second-blob fraction).
- `filtering_plane.py`: kF-kF_filt training plane with the best fits of sampled-filtering runs.
- The full list of checks every emulator must pass: plan in `docs/next_steps.md` (accuracy, extrapolation,
  derivatives, rays, minimizers incl. hull-edge check, blob profile; then smoke test, mock chains, DR1+hires chain).
- A new emulator: train it (ForestFlow `scripts/training_emulators/`, which also writes its l1O covariance), add
  its label to the cup1d allowlists if it is not a `forest_mpg7*` variant (`emulator/factory.py`,
  `numerics/backend.py`, `numerics/projection.py`), then `run_eval.py <label>`.

## Results

See the pages in `docs/reports/` and the entries of `docs/lessons_learned.md` (2026-12-19 onwards).
