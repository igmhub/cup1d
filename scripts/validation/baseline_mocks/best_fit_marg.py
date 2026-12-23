"""Best-fit P1D and residual figures of a chain with analytic marginalization (2026-12-21).

The marginalized coefficients (R_coeff) at their conditional best fit at the minimizer's best fit (compiled
likelihood, ``marg_best``), then the same model without marginalization evaluated there: its data chi2 equals
``chi2_profile``. Writes best_fit_p1d / best_fit_residuals into <chain_1>/best_fit_marg/ and best_fit.json.
Usage: python best_fit_marg.py <chain_1> [<chain_1> ...]
"""
import copy
import json
import os
import sys

import numpy as np

from cup1d.inference import Analysis
from cup1d.postprocessing.p1d import P1DPlotter
from cup1d.postprocessing.posterior.p1d import plot_best_fit
import matplotlib.pyplot as plt

for folder in sys.argv[1:]:
    an = Analysis.from_results(f"{folder}/sampler_results.npy")
    f = an.fitter
    out = f.compiled_residuals._batch_posterior(np.asarray(f.mle_cube)[None])
    best = np.asarray(out["marg_best"][0], dtype=float)
    point = dict(f.parameters_from_sampling_point(f.mle_cube))
    point.update({name: float(v) for name, v in zip(f.like.marg_names, best)})
    args = copy.deepcopy(an.args)
    args.analytic_marg = None
    plain = Analysis(args, out_folder=None)
    plotter = P1DPlotter(plain.fitter.like)
    bins, chi2, dof = plotter.prepare(point)
    n_par = len(f.like.free_params) + len(f.like.marg_names)
    dof = plotter.ndata - n_par
    target = os.path.join(folder, "best_fit_marg")
    os.makedirs(target, exist_ok=True)
    for residuals, name in ((True, "best_fit_residuals"), (False, "best_fit_p1d")):
        fig = plot_best_fit(bins, chi2, dof, ndata=plotter.ndata, residuals=residuals,
                            title="best fit (R_coeff at its conditional best fit)")
        for fmt in ("png", "pdf"):
            fig.savefig(os.path.join(target, f"{name}.{fmt}"), bbox_inches="tight", dpi=150 if fmt == "png" else None)
        plt.close(fig)
    star = f.best_fit_star(blinded=False)
    json.dump({"Delta2_star_unblinded": float(star["Delta2_star"]),
               "n_star_unblinded": float(star["n_star"]), "chi2": float(chi2), "chi2_profile": float(out["chi2_profile"][0]), "ndata": int(plotter.ndata),
               "n_par": n_par, "point": {k: float(v) for k, v in point.items()}},
              open(os.path.join(target, "best_fit.json"), "w"), indent=1)
    print("done", folder, "chi2", round(float(chi2), 2), "profile", round(float(out["chi2_profile"][0]), 2), flush=True)
