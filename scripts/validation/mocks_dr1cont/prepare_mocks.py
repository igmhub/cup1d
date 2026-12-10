"""Build the DR1-contaminant simulation mocks, check them, and rescale the
cosmic-variance covariance of the single-box mocks.

For each simulation: builds the likelihood of
``configs/mocks/<sim>/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml``
and of its null-contaminant base config, and prints
- the ratio of the contaminated to the null mock P1D (per data set: range and
  the mean at low k, where the HCDs act);
- that the contaminant truth is in ``like.truth`` (the minimizer start of
  ``refit_with_cv.py --igm_truth``);
- chi2 of the fit model at the truth on the new mock against the null mock
  (the contaminants must not add misspecification: equal for the MPG mocks,
  whose IGM truth is exact).

Cosmic variance (nyx_central, nyx_seed, accel2): the variance is in the
Lyman-alpha field and the contaminants multiply it, so the covariance of the
contaminated mock is ``cov_rel x outer(mock, mock)`` with the contaminated
mock (the additive metal term, which carries none, is neglected: it is
sub-per-cent of the P1D). ``cov_rel`` comes from ``cv_covariance.py``
(``$SCRATCH/cv_covariance_v3``, 4000 realizations); the new files go to
``$SCRATCH/cv_covariance_v3_dr1cont`` with the same keys.

Run from the cup1d repository (login node, ~10 min)::

    python scripts/validation/mocks_dr1cont/prepare_mocks.py
"""
import os
from pathlib import Path

import numpy as np

SIMS = ["mpg_central", "mpg_seed", "nyx_central", "nyx_seed", "accel2", "sherwood"]
try:  # the simulations of make_sim_configs.py
    from make_sim_configs import NYX, MPG
except ImportError:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_sim_configs import NYX, MPG
SIMS += NYX + MPG
SINGLE_BOX = {"nyx_central", "nyx_seed", "accel2", "sherwood"} | set(NYX)
ONLY = os.environ.get("MOCKS_ONLY", "").split(",") if os.environ.get("MOCKS_ONLY") else None
BASE = "DESIY1_QMLE3__Karacayli2022_forest_mpg_gp"
CV_IN = Path(os.path.expandvars(os.environ.get("CV_IN", "$SCRATCH/cv_covariance_v3")))
CV_OUT = Path(os.path.expandvars(os.environ.get("CV_OUT", "$SCRATCH/cv_covariance_v3_dr1cont")))


def build(path):
    from cup1d.configuration import Args
    from cup1d.inference import Analysis

    args = Args.from_yaml(path, verbose=False, path_out=os.path.expandvars("$SCRATCH/mocks_dr1cont_check"))
    return Analysis(args, out_folder=args.out_folder)


def main():
    CV_OUT.mkdir(parents=True, exist_ok=True)
    for sim in (s for s in SIMS if ONLY is None or s in ONLY):
        new = build(f"configs/mocks/{sim}/{BASE}_dr1cont.yaml")
        old = build(f"configs/mocks/{sim}/{BASE}.yaml")
        print(f"\n===== {sim}")
        labels = list(new.like.data)
        for key in labels:
            d_new, d_old = new.like.data[key], old.like.data[key]
            ratio = d_new.full_P1D_kms / d_old.full_P1D_kms
            low = d_new.full_k_ikms < 0.003
            print(f"  {key}: contaminated / null P1D {ratio.min():.3f} to {ratio.max():.3f}, "
                  f"mean at k < 0.003 s/km {ratio[low].mean():.3f}")
        truth = new.like.truth.get("like_params", {})
        cont = [n for n in new.fitter.like.free_param_names if n.startswith(("f_", "s_", "HCD_"))]
        recorded = [n for n in cont if truth.get(n) is not None and np.isfinite(truth.get(n))]
        print(f"  contaminant truth in like.truth: {len(recorded)} of {len(cont)} free contaminant parameters")
        for analysis, tag in ((old, "null mock"), (new, "DR1-contaminant mock")):
            point = {n: v for n, v in analysis.like.truth.get("like_params", {}).items()
                     if n in analysis.fitter.like.free_param_names and v is not None}
            try:
                print(f"  chi2 at the truth, {tag}: {analysis.like.get_chi2(point):.2f}")
            except Exception as error:  # incomplete truth (Nyx IGM): reported, not fatal
                print(f"  chi2 at the truth, {tag}: not available ({error!r})")
        if sim not in SINGLE_BOX:
            continue
        src = CV_IN / f"{sim}_{BASE.rsplit('_forest', 1)[0]}.npz"
        cv = dict(np.load(src, allow_pickle=True))
        mock_old = np.concatenate([old.like.data[str(k)].full_P1D_kms for k in cv["data_labels"]])
        mock_new = np.concatenate([new.like.data[str(k)].full_P1D_kms for k in cv["data_labels"]])
        check = np.max(np.abs(cv["cov_rel"] * np.outer(mock_old, mock_old) - cv["cov"])) / np.max(np.abs(cv["cov"]))
        print(f"  {src.name}: cov = cov_rel x outer(null mock) to {check:.1e}")
        cv["cov"] = cv["cov_rel"] * np.outer(mock_new, mock_new)
        cv["mock"] = mock_new
        out = CV_OUT / src.name
        np.savez(out, **cv)
        print(f"  wrote {out} (diagonal / old: {np.min(np.diag(cv['cov']) / (cv['cov_rel'].diagonal() * mock_old**2)):.3f}"
              f" to {np.max(np.diag(cv['cov']) / (cv['cov_rel'].diagonal() * mock_old**2)):.3f})")


if __name__ == "__main__":
    main()
