"""Exact-Hessian errors at the posterior mean of a chain (unit cube) instead of the minimizer.

    python scripts/validation/hessian_errors/hessian_at_mean.py label=folder ...
"""
import json
import os
import sys

import numpy as np

from cup1d.inference.analysis import Analysis

out = {}
for item in sys.argv[1:]:
    label, folder = item.split("=", 1)
    analysis = Analysis.from_results(os.path.join(folder, "minimizer_results.npy"))
    fitter = analysis.fitter
    if fitter.numerical_backend != "jax":
        fitter.set_numerical_backend("jax")
    chain = np.load(os.path.join(folder, "chain.npy"), mmap_mode="r")
    mean = np.asarray(chain.reshape(-1, chain.shape[-1]).mean(axis=0))
    row = {}
    for where, cube in (("minimizer", np.array(fitter.mle_cube)), ("chain_mean", mean)):
        fitter.mle_cube = cube
        try:
            fitter.estimate_mle_errors(method="exact")
            sigma = np.sqrt(np.diag(fitter.mle_cosmo_covariance))
            row[where] = {"Delta2_star": float(sigma[0]), "n_star": float(sigma[1]),
                          "corr": float(fitter.mle_cosmo_correlation[0, 1])}
        except ValueError as error:
            row[where] = {"error": str(error)}
        print(label, where, row[where], flush=True)
    out[label] = row
json.dump(out, open(os.path.expandvars("$SCRATCH/hessian_errors/at_mean.json"), "w"), indent=1)
