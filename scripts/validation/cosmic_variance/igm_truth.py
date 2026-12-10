"""IGM truth of a non-MPG simulation mock from fits at the true cosmology.

T0, gamma and kF measured in a simulation run with another code (Nyx,
ACCEL2) need not mean the same as in the MPG training suite of ForestFlow.
The IGM "truth" of such a mock is instead the best fit of the mock with the
cosmology fixed to the simulation's, contaminants and systematics fixed to
their null values, the mean flux fixed to the simulation's at every data
redshift (``--fit_mean_flux`` frees it), and only the thermal and pressure
histories (sigT_kms, gamma, kF_kms) free. This script runs that fit
for several numbers of IGM redshift nodes (the same for tau_eff, sigT_kms,
gamma and kF_kms) and stores chi2, dof, probability and the best-fit
histories, to choose the node count that fits the mock without fitting noise
(see igm_truth_nodes.py (notebook)).

Usage (from the cup1d repository, login node is fine)::

    python scripts/validation/cosmic_variance/igm_truth.py \\
        configs/mocks/nyx_central/DESIY1_QMLE3_forest_mpg_gp.yaml \\
        --nodes 2 3 4 5 6 8 11 --path_out $SCRATCH/cv_igm_truth/nyx_central

Each fit starts from the lowest-chi2 fit with fewer nodes (its IGM histories
matched at the new nodes), so the minimizer cannot stop above a solution it
already found (cold starts gave chi2 20.9 with 4 nodes vs 17.9 with 3).
"""

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as chi2_dist

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "data"))

IGM_FAMILIES = ("tau_eff", "sigT_kms", "gamma", "kF_kms")


def igm_only_options(config, n_nodes, mean_flux_z=None):
    """Overrides: cosmology fixed at the simulation's (true_cosmo_label), n nodes for every IGM history, and no free
    node for contaminants and systematics (fixed at their null values).

    ``mean_flux_z``: tau_eff gets one node per redshift (set to the mean flux
    of the simulation and held fixed by :func:`fix_mean_flux`).
    """
    from cup1d.configuration import Args

    base = Args.from_yaml(config, verbose=False)
    fid_igm = {f"n_{family}": n_nodes for family in IGM_FAMILIES}
    if mean_flux_z is not None:
        fid_igm["n_tau_eff"] = len(mean_flux_z)
        fid_igm["tau_eff_znodes"] = np.asarray(mean_flux_z, dtype=float)
    return dict(
        fix_cosmo=True,
        # held at the simulation's own cosmology, not the fiducial (Planck18)
        fid_cosmo_label=base.true_cosmo_label,
        fid_igm=fid_igm,
        fid_cont={f"n_{name}": 0 for name in base.cont_params},
        fid_syst={f"n_{name}": 0 for name in base.syst_params},
    )


MATCHED = (("mF", "tau_eff"), ("sigT_kms", "sigT_kms"), ("gamma", "gamma"), ("kF_kms", "kF_kms"))


def match_histories(fitter, start, pars):
    """Set the IGM coefficients of ``pars`` so that the histories reproduce those
    of an earlier fit (``start``: a summary of :func:`fit`, other node count).

    Bounded least squares on ln(history / target) at the redshifts of the
    earlier fit, in unit-cube coordinates (no emulator call).
    """
    from scipy.optimize import least_squares

    from cup1d.postprocessing.fit.igm import igm_at_point

    igm = fitter.like.theory.model_igm
    z = np.asarray(start["z"], dtype=float)
    target = {q: np.asarray(start["best_fit"][q], dtype=float) for q, _ in MATCHED}
    names = [n for n in pars if n.rsplit("_", 1)[0] in IGM_FAMILIES]
    point = {n: pars[n]["value"] for n in pars}

    def to_value(name, u):
        par = pars[name]
        return par["min_value"] + u * (par["max_value"] - par["min_value"])

    def residuals(u):
        trial = dict(point, **{n: to_value(n, ui) for n, ui in zip(names, u)})
        hist = igm_at_point(igm, trial, z)
        out = []
        for q, _ in MATCHED:
            ok = np.isfinite(target[q]) & (target[q] > 0)
            out.append(np.log(np.asarray(hist[q])[0][ok] / target[q][ok]))
        return np.concatenate(out)

    u0 = np.array([(pars[n]["value"] - pars[n]["min_value"])
                   / (pars[n]["max_value"] - pars[n]["min_value"]) for n in names])
    sol = least_squares(residuals, np.clip(u0, 1e-6, 1 - 1e-6), bounds=(0, 1))
    for n, ui in zip(names, sol.x):
        pars[n]["value"] = to_value(n, ui)
    print(f"start from the {start['n_nodes']}-node fit: histories matched to "
          f"rms {np.sqrt(np.mean(sol.fun ** 2)):.2e} (ln)", flush=True)
    return pars


# emulator input of the training hull -> IGM family of the fit
HULL_FAMILY = {"mF": "tau_eff", "sigT_Mpc": "sigT_kms", "gamma": "gamma", "kF_Mpc": "kF_kms"}


def hull_violations_at(like, point):
    """``(input_1, input_2, redshifts)`` of every hull projection violated at a physical point."""
    like._emulator_inputs_per_dataset(point)
    z_union = like._union_emulator_grid()[0]
    return like.theory.hull_violations(z_union, like._union_emulator_call)


def families_to_refit(violations):
    """IGM families blamed for hull violations: those in a violated pair; in a pair of the mean
    flux with another IGM input, only the other one (the mean flux is the best-measured IGM
    quantity of a simulation). Pairs with only cosmology inputs blame nothing (cosmology is held)."""
    out = set()
    for a, b, _ in violations:
        fams = [HULL_FAMILY[x] for x in (a, b) if x in HULL_FAMILY]
        if len(fams) == 2 and "tau_eff" in fams:
            fams = [f for f in fams if f != "tau_eff"]
        out.update(fams)
    return sorted(out)


def start_at_true_igm(analysis, pars, truth_igm, max_rounds=3):
    """Start point with the simulation's own IGM histories, inside the emulator hull.

    The IGM coefficients of ``pars`` are matched to the true histories of the mock
    (``truth_igm``: z, tau_eff, sigT_kms, gamma, kF_kms, as in ``like.truth["igm"]``) with
    :func:`match_histories`; the other parameters keep their values (the truth). If the
    emulator inputs are then outside the training hull, the IGM families blamed for it
    (:func:`families_to_refit`) are fitted to the mock with every other parameter held,
    and the hull is checked again (at most ``max_rounds`` refits, adding families). Their
    node count is that of the configuration (4 in the baseline).
    """
    fitter, like = analysis.fitter, analysis.like
    z = np.asarray(truth_igm["z"], dtype=float)
    target = {"mF": np.exp(-np.asarray(truth_igm["tau_eff"], dtype=float))}
    for q in ("sigT_kms", "gamma", "kF_kms"):
        target[q] = np.asarray(truth_igm[q], dtype=float)
    pars = match_histories(fitter, {"z": z, "best_fit": target, "n_nodes": "true"}, pars)
    point = {n: p["value"] for n, p in pars.items()}
    print(f"start at the true IGM histories of the simulation: chi2 {like.get_chi2(point):.2f}", flush=True)
    refit = []
    for _ in range(max_rounds):
        violations = hull_violations_at(like, point)
        if not violations:
            print("start inside the training hull", flush=True)
            break
        print("start OUTSIDE the training hull in " + "; ".join(
            f"{a}-{b} at z = {', '.join(map(str, zz))}" for a, b, zz in violations), flush=True)
        new = [f for f in families_to_refit(violations) if f not in refit]
        if not new:
            print("no IGM family left to refit (cosmology inputs outside): start kept", flush=True)
            break
        refit += new
        names = [n for n in pars if n.rsplit("_", 1)[0] in refit]
        saved = {n: like.free_params[n].get("fixed", False) for n in like.free_params}
        for n in like.free_params:
            like.free_params[n]["fixed"] = n not in names
        analysis.run_minimizer(pars, mask_pars=True, restart=True, estimate_errors=False)
        best = fitter.parameters_from_sampling_point(fitter.mle_cube)
        for n in names:
            value = best[n]["value"] if isinstance(best[n], dict) else best[n]
            pars[n]["value"] = float(value)
        for n, f in saved.items():
            like.free_params[n]["fixed"] = f
        point = {n: p["value"] for n, p in pars.items()}
        print(f"refitted {', '.join(refit)} ({len(names)} coefficients), other parameters at the truth: "
              f"chi2 {like.get_chi2(point):.2f}", flush=True)
    return pars


def fix_mean_flux(fitter, pars, truth):
    """tau_eff nodes such that the mean flux is the simulation's, held fixed."""
    from scipy.optimize import least_squares

    from cup1d.postprocessing.fit.igm import igm_at_point

    igm = fitter.like.theory.model_igm
    names = [n for n in pars if n.rsplit("_", 1)[0] == "tau_eff"]
    z, target = np.asarray(truth["z"], dtype=float), np.asarray(truth["mF"], dtype=float)
    point = {n: pars[n]["value"] for n in pars}

    def value(name, u):
        return pars[name]["min_value"] + u * (pars[name]["max_value"] - pars[name]["min_value"])

    def residuals(u):
        trial = dict(point, **{n: value(n, ui) for n, ui in zip(names, u)})
        return np.log(np.asarray(igm_at_point(igm, trial, z)["mF"])[0] / target)

    u0 = np.array([(pars[n]["value"] - pars[n]["min_value"]) / (pars[n]["max_value"] - pars[n]["min_value"])
                   for n in names])
    sol = least_squares(residuals, np.clip(u0, 1e-6, 1 - 1e-6), bounds=(0, 1))
    for n, ui in zip(names, sol.x):
        pars[n]["value"] = value(n, ui)
        fitter.like.free_params[n]["fixed"] = True
    print(f"mean flux fixed to the simulation at {len(z)} redshifts: max |ln mF / mF_sim| "
          f"{np.max(np.abs(sol.fun)):.1e}", flush=True)
    return pars


def fit(config, n_nodes, path_out, start=None, sim_mean_flux=None, extra_cov=None):
    """Run one IGM-only minimization; return its summary (JSON-serialisable).

    ``start``: summary of an earlier fit (another node count) whose IGM
    histories give the starting point (otherwise the fiducial IGM).
    ``sim_mean_flux``: ``{"z", "mF"}`` of the simulation at the data redshifts;
    the mean flux is then held at it and only sigT, gamma and kF are fitted.
    ``extra_cov``: cosmic-variance covariance (``cv_covariance.py`` npz) added
    to the data covariance, as in the mock minimizers.
    """
    from cup1d.configuration import Args
    from cup1d.inference import Analysis
    from cup1d.postprocessing.fit.igm import igm_at_point
    from cup1d.postprocessing.p1d.bins import P1DPlotter

    options = igm_only_options(config, n_nodes,
                               None if sim_mean_flux is None else sim_mean_flux["z"])
    if extra_cov is not None:
        options["extra_cov_file"] = os.path.expandvars(extra_cov)
    args = Args.from_yaml(config, verbose=False, path_out=str(path_out), out_folder=None, **options)
    analysis = Analysis(args, out_folder=args.out_folder)
    pars = analysis.fitter.initial_parameters()
    if start is not None:
        pars = match_histories(analysis.fitter, start, pars)
    if sim_mean_flux is not None:
        pars = fix_mean_flux(analysis.fitter, pars, sim_mean_flux)
    analysis.run_minimizer(pars, mask_pars=sim_mean_flux is not None, restart=True,
                           estimate_errors=False)
    fitter = analysis.fitter
    like = fitter.like
    point = fitter.parameters_from_sampling_point(fitter.mle_cube)
    _, chi2, dof = P1DPlotter(like).prepare(point)
    data = next(iter(like.data.values()))
    z = np.unique(np.asarray(data.z, dtype=float))
    best = igm_at_point(like.theory.model_igm, point, z)
    return {
        "n_nodes": n_nodes,
        "n_free": len(like.free_param_names) - sum(bool(p.get("fixed")) for p in like.free_params.values()),
        "mean_flux": "simulation (fixed)" if sim_mean_flux is not None else "fitted",
        "free_params": list(like.free_param_names),
        "chi2": float(chi2),
        "dof": int(dof),
        "prob": float(chi2_dist.sf(chi2, dof)),
        "z": z.tolist(),
        "best_fit": {q: np.asarray(best[q])[0].tolist() for q in ("mF", "T0", "gamma", "kF_kms", "sigT_kms")},
        "folder": str(fitter.save_directory),
        "start_nodes": None if start is None else start["n_nodes"],
    }


def simulation_igm(config):
    """IGM measured in the simulation (``mock_igm_truth`` of the mock data), and
    its mean flux at the data redshifts (log-interpolated between snapshots)."""
    from cup1d.inference import Analysis
    from cup1d.configuration import Args
    from cup1d.postprocessing.posterior.histories import mock_igm_truth

    analysis = Analysis(Args.from_yaml(config, verbose=False))
    data = next(iter(analysis.like.data.values()))
    truth, notes = mock_igm_truth(data)
    zsim, mf = np.asarray(truth["z"], dtype=float), np.asarray(truth["mF"], dtype=float)
    order = np.argsort(zsim)
    zdata = np.unique(np.asarray(data.z, dtype=float))
    mean_flux = {"z": zdata.tolist(),
                 "mF": np.exp(np.interp(zdata, zsim[order], np.log(mf[order]))).tolist()}
    return {k: np.asarray(v, dtype=float).tolist() for k, v in truth.items()}, notes, mean_flux


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--nodes", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 11])
    parser.add_argument("--path_out", required=True)
    parser.add_argument("--start_json", default=None,
                        help="igm_truth.json of an earlier scan: its fits with up to the same number "
                        "of nodes are candidate starting points")
    parser.add_argument("--extra_cov", default=None,
                        help="cosmic-variance covariance (npz of cv_covariance.py) added to the data's")
    parser.add_argument("--fit_mean_flux", action="store_true",
                        help="fit tau_eff too (default: mean flux fixed to the simulation's at every "
                        "data redshift, only sigT, gamma and kF fitted)")
    parser.add_argument("--two_fluid_mean_flux", action="store_true",
                        help="hold the mean flux at the simulation's divided by the single-fluid / "
                        "two-fluid ratio of nyx_3 / nyx_3_ic (mocks corrected to two-fluid IC)")
    parser.add_argument("--cold", action="store_true",
                        help="start every fit from the fiducial IGM (default: from the lowest-chi2 "
                        "fit with fewer nodes, so that more nodes never fit worse)")
    arguments = parser.parse_args()
    out = Path(arguments.path_out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"config": arguments.config, "fits": []}
    results["simulation"], results["simulation_notes"], mean_flux = simulation_igm(arguments.config)
    results["mean_flux"] = "fitted" if arguments.fit_mean_flux else "simulation (fixed)"
    if arguments.two_fluid_mean_flux and not arguments.fit_mean_flux:
        from cup1d.p1ds.synthetic.single_fluid_ic import single_fluid_mean_flux_ratio
        mean_flux["mF"] = (np.asarray(mean_flux["mF"])
                           / single_fluid_mean_flux_ratio(np.asarray(mean_flux["z"]))).tolist()
        results["mean_flux"] = "simulation / single-fluid ratio (two-fluid estimate, fixed)"
    results["extra_cov"] = arguments.extra_cov
    previous = []
    if arguments.start_json:
        previous = json.loads(Path(arguments.start_json).read_text())["fits"]
    for n in arguments.nodes:
        fewer = ([f for f in previous if f["n_nodes"] <= n]
                 + [f for f in results["fits"] if f["n_nodes"] < n])
        start = None if arguments.cold or not fewer else min(fewer, key=lambda f: f["chi2"])
        summary = fit(arguments.config, n, out / f"igm_n{n}", start=start,
                      sim_mean_flux=None if arguments.fit_mean_flux else mean_flux,
                      extra_cov=arguments.extra_cov)
        print(f"n_nodes {n}: chi2 {summary['chi2']:.2f} dof {summary['dof']} "
              f"prob {summary['prob']:.3g}", flush=True)
        results["fits"].append(summary)
        (out / "igm_truth.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
