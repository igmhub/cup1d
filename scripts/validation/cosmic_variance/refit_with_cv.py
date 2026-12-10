"""Minimizer of a simulation mock with its cosmic-variance covariance added.

Runs the full fit of a mock configuration (as ``data_sampler.py --stage
minimize``) with ``extra_cov_file`` set to the covariance of
``cv_covariance.py`` (optionally scaled), then prints the recovery of the
validation targets (``scripts/validation/recovery_targets.py``).

With ``--igm_truth`` the minimizer starts at the truth: true cosmology, null
contaminants and systematics, the IGM histories of the fixed-cosmology fit
(simulation mean flux, fitted thermal state and pressure, ``igm_truth.py``),
matched at the nodes of this configuration. The minimum is close to it, so
the fit converges much faster than from the fiducial point.

Usage (from the cup1d repository, login node)::

    python scripts/validation/cosmic_variance/refit_with_cv.py \\
        configs/mocks/nyx_central/DESIY1_QMLE3_forest_mpg_gp.yaml \\
        --extra_cov $SCRATCH/cv_covariance_v2/nyx_central_DESIY1_QMLE3.npz \\
        --igm_truth $SCRATCH/cv_igm_truth_mf/nyx_central/igm_truth.json \\
        --path_out $SCRATCH/mocks_ff_cv
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "data"))
sys.path.insert(0, str(REPO / "scripts" / "validation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def scaled_copy(path, scale, out_dir):
    """The covariance file with ``cov`` times ``scale`` (written next to the outputs)."""
    data = dict(np.load(path, allow_pickle=True))
    data["cov"] = data["cov"] * scale
    out = Path(out_dir) / f"{Path(path).stem}_x{scale:g}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **data)
    return str(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--extra_cov", required=True, help="npz of cv_covariance.py")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply the extra covariance")
    parser.add_argument("--path_out", required=True)
    parser.add_argument("--igm_truth", default=None,
                        help="igm_truth.json: start at the truth with these IGM histories")
    parser.add_argument("--igm_nodes", type=int, default=4)
    parser.add_argument("--fit_igm_nodes", type=int, default=None,
                        help="nodes of every IGM history in the fit (default: the configuration's)")
    parser.add_argument("--start_results", default=None,
                        help="with --igm_truth: start from the minimum of this earlier result "
                             "(minimizer_results.npy) instead of the truth (As, ns kept at the "
                             "truth with --fix_cosmo)")
    parser.add_argument("--fix_cosmo", action="store_true",
                        help="with --igm_truth: hold As and ns at the truth (profile chi2 at the "
                             "true cosmology; compare with the free fit)")
    parser.add_argument("--emu_resolution_correction", default=None,
                        help="emulator resolution correction (cup1d.theory.resolution_correction)")
    parser.add_argument("--fix_cont", action="store_true",
                        help="with --igm_truth: hold contaminants and systematics at the truth "
                             "(only cosmology and IGM vary)")
    arguments = parser.parse_args()

    from cup1d.configuration import Args
    from cup1d.inference import Analysis
    from data_sampler import minimize
    from igm_truth import match_histories
    from recovery_targets import recovery

    extra = os.path.expandvars(arguments.extra_cov)
    if arguments.scale != 1:
        extra = scaled_copy(extra, arguments.scale, arguments.path_out)
    igm_override = {}
    if arguments.fit_igm_nodes is not None:
        from igm_truth import IGM_FAMILIES

        igm_override["fid_igm"] = {f"n_{family}": arguments.fit_igm_nodes for family in IGM_FAMILIES}
        print(f"IGM histories with {arguments.fit_igm_nodes} nodes each", flush=True)
    if arguments.emu_resolution_correction:
        igm_override["emu_resolution_correction"] = arguments.emu_resolution_correction
        print(f"emulator resolution correction: {arguments.emu_resolution_correction}", flush=True)
    args = Args.from_yaml(arguments.config, verbose=False, path_out=arguments.path_out,
                          out_folder=None, extra_cov_file=extra, **igm_override)
    if arguments.igm_truth is None:
        analysis = minimize(args, rank=0)
    else:
        import json

        analysis = Analysis(args, out_folder=args.out_folder)
        fitter, like = analysis.fitter, analysis.like
        pars = fitter.initial_parameters()
        truth = like.truth.get("like_params", {})
        for name in pars:
            value = truth.get(name)
            if value is not None and np.isfinite(value):
                pars[name]["value"] = float(np.clip(value, pars[name]["min_value"], pars[name]["max_value"]))
        runs = json.loads(Path(os.path.expandvars(arguments.igm_truth)).read_text())["fits"]
        start = [f for f in runs if f["n_nodes"] == arguments.igm_nodes][0]
        pars = match_histories(fitter, start, pars)
        point = {n: p["value"] for n, p in pars.items()}
        print(f"start at the truth (IGM of {arguments.igm_truth}): chi2 {like.get_chi2(point):.2f}", flush=True)
        if arguments.start_results:
            previous = Analysis.from_results(os.path.expandvars(arguments.start_results))
            best = previous.fitter.parameters_from_sampling_point(previous.fitter.mle_cube)
            for name in pars:
                if name in best and not (arguments.fix_cosmo and name in ("As", "ns")):
                    pars[name]["value"] = float(np.clip(best[name], pars[name]["min_value"],
                                                        pars[name]["max_value"]))
            point = {n: p["value"] for n, p in pars.items()}
            print(f"start from {arguments.start_results}: chi2 {like.get_chi2(point):.2f}", flush=True)
        if arguments.fix_cosmo:
            for name in ("As", "ns"):
                like.free_params[name]["fixed"] = True
            print("cosmology held at the truth (As, ns)", flush=True)
        if arguments.fix_cont:
            igm_names = {n for m in like.theory.model_igm.models.values() for n in m.get_parameters()}
            held = [n for n in pars if n not in igm_names and n not in ("As", "ns")]
            for name in held:
                value = truth.get(name)
                if value is not None and np.isfinite(value):
                    pars[name]["value"] = float(np.clip(value, pars[name]["min_value"], pars[name]["max_value"]))
                like.free_params[name]["fixed"] = True
            point = {n: p["value"] for n, p in pars.items()}
            print(f"{len(held)} contaminant/systematic parameters held at the truth; chi2 {like.get_chi2(point):.2f}",
                  flush=True)
        masked = arguments.fix_cosmo or arguments.fix_cont
        analysis.run_minimizer(pars, mask_pars=masked, restart=True, estimate_errors=not masked)
        print(f"Minimizer done: chi2 = {fitter.mle_chi2:.2f}, results in {fitter.save_directory}", flush=True)
    result = Path(analysis.fitter.save_directory) / "minimizer_results.npy"
    print(f"extra_cov_file {extra}")
    if not (arguments.fix_cosmo or arguments.fix_cont):
        recovery(str(result))
    else:
        fitter = analysis.fitter
        best = fitter.parameters_from_sampling_point(fitter.mle_cube)
        print("best fit vs truth (As, ns):", {n: (float(best[n]), like.truth.get("like_params", {}).get(n)) for n in ("As", "ns") if n in best})


if __name__ == "__main__":
    main()
