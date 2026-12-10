"""chi2 of the single-box mocks at the simulation's own IGM against the fitted IGM truth.

For each mock (and mpg_central as a control) the cosmology and contaminants
are set to the truth, and the IGM to
  (a) the IGM measured in the simulation (``simulation_igm``: per-snapshot
      mF, sigT_kms, gamma, kF_kms; NaN entries skipped), matched by the
      model's histories at the data redshifts (``match_histories``), or
  (b) the fitted IGM truth of ``$SCRATCH/cv_igm_truth_mf/<sim>/igm_truth.json``
      (4 nodes, mean flux of the simulation), the minimizer start of
      ``refit_with_cv.py --igm_truth``.
chi2 on the null-contaminant mock (where (b) was fitted) and on the DR1
contaminant mock, DR1 + hires covariance without cosmic variance.

Run from the cup1d repository::

    python scripts/validation/mocks_dr1cont/igm_truth_chi2.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "validation" / "cosmic_variance"))
BASE = "DESIY1_QMLE3__Karacayli2022_forest_mpg_gp"
SIMS = ["mpg_central", "nyx_central", "nyx_seed", "accel2"]


def main():
    from cup1d.configuration import Args
    from cup1d.inference import Analysis
    from igm_truth import match_histories, simulation_igm

    for sim in SIMS:
        sim_truth, notes, _ = simulation_igm(f"configs/mocks/{sim}/{BASE}.yaml")
        keys = [k for k in ("mF", "sigT_kms", "gamma", "kF_kms") if k in sim_truth]
        finite = {k: int(np.isfinite(np.asarray(sim_truth[k], float)).sum()) for k in keys}
        start_sim = {"n_nodes": "simulation", "z": sim_truth["z"],
                     "best_fit": {k: sim_truth.get(k, [np.nan] * len(sim_truth["z"]))
                                  for k in ("mF", "sigT_kms", "gamma", "kF_kms")}}
        path = Path(os.path.expandvars(f"$SCRATCH/cv_igm_truth_mf/{sim}/igm_truth.json"))
        fitted = None
        if path.is_file():
            fitted = [f for f in json.loads(path.read_text())["fits"] if f["n_nodes"] == 4][0]
        print(f"\n===== {sim}: simulation IGM entries {finite}; notes: {'; '.join(notes) or '-'}", flush=True)
        for tag, suffix in (("null mock", ""), ("DR1-contaminant mock", "_dr1cont")):
            args = Args.from_yaml(f"configs/mocks/{sim}/{BASE}{suffix}.yaml", verbose=False,
                                  path_out=os.path.expandvars("$SCRATCH/mocks_dr1cont_check"))
            analysis = Analysis(args, out_folder=None)
            fitter, like = analysis.fitter, analysis.like
            base = fitter.initial_parameters()
            truth = like.truth.get("like_params", {})
            for name in base:
                value = truth.get(name)
                if value is not None and np.isfinite(value) and not name.split("_")[0] in ("tau", "sigT", "gamma", "kF"):
                    base[name]["value"] = float(np.clip(value, base[name]["min_value"], base[name]["max_value"]))
            line = []
            for label, start in (("simulation IGM", start_sim), ("fitted IGM truth", fitted)):
                if start is None:
                    line.append(f"{label}: n/a")
                    continue
                pars = match_histories(fitter, start, {n: dict(p) for n, p in base.items()})
                point = {n: p["value"] for n, p in pars.items()}
                line.append(f"{label}: chi2 {like.get_chi2(point):.2f}")
            print(f"  {tag} ({sum(len(d.full_P1D_kms) for d in like.data.values())} points): " + "; ".join(line), flush=True)


if __name__ == "__main__":
    main()
