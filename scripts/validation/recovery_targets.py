"""Recovery of the validation targets in a mock or forecast minimizer result.

Delta2_star and n_star (required) and the mean flux, T0 and gamma histories
(reported) at the minimum vs the truth, in units of the Gauss-Newton errors
(IGM errors propagated linearly from the parameter covariance). See
docs/roadmap_dr1_hires.md, "Validation targets".

    python scripts/validation/recovery_targets.py <chain_N/minimizer_results.npy> \
        [--igm_truth $SCRATCH/cv_igm_truth_mf/<sim>/igm_truth.json]

``--igm_truth``: IGM truth of a single-box mock (Nyx, ACCEL2), whose mock file
records mpg_central's IGM: the true IGM parameters are those whose histories
match the fitted truth (``igm_truth.py``, 4 nodes), as in ``refit_with_cv.py``.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from cup1d.inference.analysis import Analysis


def recovery(path, igm_truth=None, igm_nodes=4):
    analysis = Analysis.from_results(path)
    fitter, like = analysis.fitter, analysis.like
    payload = np.load(path, allow_pickle=True).item()
    names = list(like.free_param_names)
    truth = payload.get("truth") or like.truth["like_params"]
    best = fitter.parameters_from_sampling_point(fitter.mle_cube)
    cov = np.asarray(payload["fit"]["mle_covariance"])
    errors = payload["fit"]["mle_cosmo_errors"]

    print(f"chi2: minimum {payload['fit']['mle_chi2']:.3f}, truth {payload.get('truth_chi2', np.nan):.3f}, "
          f"n_data {payload['n_data']}")
    star = like.theory.get_star_params_for_parameters(best)
    if not isinstance(star, dict):
        star = dict(zip(like.theory.blob_names, star))
    print("\nrequired: compressed cosmology")
    for par in ("Delta2_star", "n_star"):
        print(f"  {par:12s} truth {truth[par]:.5f}  min {star[par]:.5f}  "
              f"shift {(star[par] - truth[par]) / errors[par]:+.2f} sigma")

    truth = dict(truth)
    if igm_truth is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "cosmic_variance"))
        from igm_truth import match_histories

        runs = json.loads(Path(os.path.expandvars(igm_truth)).read_text())["fits"]
        start = [f for f in runs if f["n_nodes"] == igm_nodes][0]
        pars = fitter.initial_parameters()
        for n in pars:
            if n in truth and np.isfinite(truth[n]):
                pars[n]["value"] = float(np.clip(truth[n], pars[n]["min_value"], pars[n]["max_value"]))
        pars = match_histories(fitter, start, pars)
        families = ("tau_eff", "sigT_kms", "gamma", "kF_kms")
        truth.update({n: p["value"] for n, p in pars.items() if n.rsplit("_", 1)[0] in families})
        print(f"IGM truth: {igm_truth} ({igm_nodes} nodes)")
    if not all(np.isfinite(truth[n]) for n in names):
        print("\nIGM truth not comparable (true and fiducial IGM differ): use testing_data")
        return
    igm = like.theory.model_igm.models
    z = np.unique(np.concatenate([np.atleast_1d(d.z) for d in like.data.values()]))
    funcs = {
        "mean flux": lambda p: igm["F_model"].get_mean_flux(z, like_params=p),
        "T0 [K]": lambda p: igm["T_model"].get_T0(z, like_params=p),
        "gamma": lambda p: igm["T_model"].get_gamma(z, like_params=p),
    }
    true_pars = {n: truth[n] for n in names}
    print("\nreported: IGM histories (shift / sigma per z)")
    print("  z:        " + " ".join(f"{v:6.2f}" for v in z))
    for label, f in funcs.items():
        f0 = np.asarray(f(best), dtype=float)
        jac = np.zeros((len(z), len(names)))
        for j, n in enumerate(names):
            step = 1e-4 * max(1.0, abs(best[n]))
            shifted = dict(best, **{n: best[n] + step})
            jac[:, j] = (np.asarray(f(shifted), dtype=float) - f0) / step
        sigma = np.sqrt(np.einsum("zi,ij,zj->z", jac, cov, jac))
        shift = (f0 - np.asarray(f(true_pars), dtype=float)) / sigma
        print(f"  {label:9s} " + " ".join(f"{v:+6.2f}" for v in shift)
              + f"   (max |rel. diff| {np.max(np.abs(f0 / np.asarray(f(true_pars)) - 1)):.1e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results")
    parser.add_argument("--igm_truth", default=None)
    arguments = parser.parse_args()
    recovery(arguments.results, igm_truth=arguments.igm_truth)
