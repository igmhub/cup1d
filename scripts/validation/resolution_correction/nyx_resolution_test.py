"""nyx_central (IC-corrected null mock) with and without the emulator resolution correction.

Cosmology and contaminants at the truth (contaminants null), DR1 + hires covariance plus the
cosmic-variance covariance of the box. Stages:

- ``recorded``: chi2 at the IGM recorded in the simulation. Every IGM history gets one node per
  data redshift, matched to the simulation's mF, sigT, gamma, kF (NaN snapshots skipped). Points
  outside the training hull are evaluated anyway (hull check off) and flagged.
- ``kF``: mF, sigT, gamma held at the recorded values; kF refitted (4 nodes). The recorded mF,
  sigT, gamma are outside the MPG training hull (kF_Mpc-mF at z = 2.2) for any kF: run with
  ``--no_hull`` (the emulator extrapolates; points are counted, not rejected).
- ``thermal``: mF held at the recorded values; sigT, gamma, kF refitted (4 nodes each).

    python scripts/validation/resolution_correction/nyx_resolution_test.py --stage recorded \
        [--correction accel2_r50_r25] [--sim nyx_central]
Results are appended to ``$SCRATCH/resolution_test/<sim>_<stage>_<correction>.json``.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "validation" / "cosmic_variance"))
BASE = "DESIY1_QMLE3__Karacayli2022_forest_mpg_gp"
FAMILIES = ("tau_eff", "sigT_kms", "gamma", "kF_kms")
OUT = Path(os.path.expandvars("$SCRATCH/resolution_test"))


def build(sim, correction, nodes_per_family, hull_reject=True):
    """Analysis with IGM-only freedom; nodes_per_family: {family: n or array of z}."""
    from cup1d.configuration import Args
    from cup1d.inference import Analysis

    config = REPO / f"configs/mocks/{sim}/{BASE}.yaml"
    base = Args.from_yaml(str(config), verbose=False)
    fid_igm = {}
    for fam, spec in nodes_per_family.items():
        if np.ndim(spec):
            fid_igm[f"n_{fam}"] = len(spec)
            fid_igm[f"{fam}_znodes"] = np.asarray(spec, dtype=float)
        else:
            fid_igm[f"n_{fam}"] = int(spec)
    options = dict(
        fix_cosmo=True,
        fid_cosmo_label=base.true_cosmo_label,
        fid_igm=fid_igm,
        fid_cont={f"n_{name}": 0 for name in base.cont_params},
        fid_syst={f"n_{name}": 0 for name in base.syst_params},
        extra_cov_file=os.path.expandvars(f"$SCRATCH/cv_covariance_v3/{sim}_DESIY1_QMLE3__Karacayli2022.npz"),
        emu_resolution_correction=correction,
        hull_reject=hull_reject,
    )
    args = Args.from_yaml(str(config), verbose=False, out_folder=None,
                          path_out=str(OUT / f"{sim}_{correction}"), **options)
    return Analysis(args, out_folder=args.out_folder)


def recorded_igm(analysis):
    from cup1d.postprocessing.posterior.histories import mock_igm_truth

    data = next(iter(analysis.like.data.values()))
    truth, notes = mock_igm_truth(data)
    return {k: np.asarray(v, dtype=float) for k, v in truth.items()}, notes


def match(fitter, pars, truth, families):
    """Set the coefficients of ``families`` so their histories match the recorded IGM."""
    from scipy.optimize import least_squares
    from cup1d.postprocessing.fit.igm import igm_at_point

    igm = fitter.like.theory.model_igm
    names = [n for n in pars if n.rsplit("_", 1)[0] in families]
    point = {n: pars[n]["value"] for n in pars}
    qmap = {"tau_eff": "mF", "sigT_kms": "sigT_kms", "gamma": "gamma", "kF_kms": "kF_kms"}
    z = truth["z"]

    def value(n, u):
        return pars[n]["min_value"] + u * (pars[n]["max_value"] - pars[n]["min_value"])

    def res(u):
        trial = dict(point, **{n: value(n, ui) for n, ui in zip(names, u)})
        hist = igm_at_point(igm, trial, z)
        out = []
        for fam in families:
            q = qmap[fam]
            t = truth[q]
            ok = np.isfinite(t) & (t > 0) & (z >= 2.15) & (z <= 4.25)
            out.append(np.log(np.asarray(hist[q])[0][ok] / t[ok]))
        return np.concatenate(out)

    u0 = np.array([(pars[n]["value"] - pars[n]["min_value"]) / (pars[n]["max_value"] - pars[n]["min_value"]) for n in names])
    sol = least_squares(res, np.clip(u0, 1e-6, 1 - 1e-6), bounds=(0, 1))
    at_bound = [n for n, ui in zip(names, sol.x) if ui < 1e-4 or ui > 1 - 1e-4]
    for n, ui in zip(names, sol.x):
        pars[n]["value"] = value(n, ui)
    return pars, float(np.sqrt(np.mean(sol.fun ** 2))), at_bound


def chi2_both(like, point):
    """chi2 with the hull check, and with it off (value even if outside)."""
    with_hull = like.get_chi2(point)
    previous = like.theory.hull_reject
    like.theory.hull_reject = False
    try:
        without = like.get_chi2(point)
    finally:
        like.theory.hull_reject = previous
    return float(with_hull), float(without)


def summary(like, point, zdata):
    from cup1d.postprocessing.fit.igm import igm_at_point
    h = igm_at_point(like.theory.model_igm, point, zdata)
    return {q: np.asarray(h[q])[0].tolist() for q in ("mF", "T0", "gamma", "kF_kms", "sigT_kms")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sim", default="nyx_central")
    ap.add_argument("--stage", choices=("recorded", "kF", "thermal"), required=True)
    ap.add_argument("--correction", default="none")
    ap.add_argument("--no_hull", action="store_true",
                    help="evaluate outside the training hull (count, do not reject): the recorded IGM is outside")
    a = ap.parse_args()
    corr = None if a.correction == "none" else a.correction
    OUT.mkdir(parents=True, exist_ok=True)

    probe = build(a.sim, corr, {f: 4 for f in FAMILIES})
    zdata = np.unique(np.concatenate([np.asarray(d.z, float) for d in probe.like.data.values()]))
    truth, notes = recorded_igm(probe)
    if a.stage == "recorded":
        nodes = {f: zdata for f in FAMILIES}
    elif a.stage == "kF":
        nodes = {"tau_eff": zdata, "sigT_kms": zdata, "gamma": zdata, "kF_kms": 4}
    else:
        nodes = {"tau_eff": zdata, "sigT_kms": 4, "gamma": 4, "kF_kms": 4}
    analysis = build(a.sim, corr, nodes, hull_reject=not a.no_hull)
    fitter, like = analysis.fitter, analysis.like
    pars = fitter.initial_parameters()
    pars, rms_all, bound_all = match(fitter, pars, truth, FAMILIES)
    result = {"sim": a.sim, "stage": a.stage, "correction": a.correction, "notes": notes, "hull_reject": not a.no_hull,
              "n_points": int(sum(len(d.full_P1D_kms) for d in like.data.values())),
              "match_rms_ln": rms_all, "at_bound": bound_all}
    point = {n: p["value"] for n, p in pars.items()}
    result["chi2_start_hull"], result["chi2_start_nohull"] = chi2_both(like, point)
    if a.stage != "recorded":
        fixed = {"kF": ("tau_eff", "sigT_kms", "gamma"), "thermal": ("tau_eff",)}[a.stage]
        # the recorded kF is above the prior bound at low z and outside the training hull there;
        # start the free nodes at the best accepted point of a scan (all free nodes at the same
        # fraction u of their prior range), so the fitter does not move the fixed nodes
        free = [n for n in pars if n.rsplit("_", 1)[0] not in fixed and n.rsplit("_", 1)[0] in FAMILIES]
        scan = []
        for u in np.linspace(0.0, 1.0, 41):
            trial = dict(point, **{n: pars[n]["min_value"] + u * (pars[n]["max_value"] - pars[n]["min_value"])
                                   if n.startswith("kF") else point[n] for n in free})
            scan.append((like.get_chi2(trial), u))
        c_best, u_best = min(scan)
        result["start_scan"] = {"u": float(u_best), "chi2": float(c_best)}
        for n in free:
            if n.startswith("kF"):
                pars[n]["value"] = pars[n]["min_value"] + u_best * (pars[n]["max_value"] - pars[n]["min_value"])
        print(f"start: kF nodes at u = {u_best:.3f} of their prior range, chi2 {c_best:.2f}", flush=True)
        for n in pars:
            if n.rsplit("_", 1)[0] in fixed:
                like.free_params[n]["fixed"] = True
        analysis.run_minimizer(pars, mask_pars=True, restart=True, estimate_errors=False)
        point = fitter.parameters_from_sampling_point(fitter.mle_cube)
        point = {n: (p["value"] if isinstance(p, dict) else p) for n, p in point.items()}
        result["chi2_fit_hull"], result["chi2_fit_nohull"] = chi2_both(like, point)
    result["z"] = zdata.tolist()
    result["igm"] = summary(like, point, zdata)
    result["recorded"] = {q: np.interp(zdata, truth["z"][np.isfinite(truth[q])], truth[q][np.isfinite(truth[q])]).tolist()
                          for q in ("mF", "T0", "gamma", "kF_kms") if q in truth}
    path = OUT / f"{a.sim}_{a.stage}_{a.correction}{'_nohull' if a.no_hull else ''}.json"
    path.write_text(json.dumps(result, indent=1))
    keys = [k for k in result if k.startswith("chi2")]
    print("RESULT", a.sim, a.stage, a.correction, {k: round(result[k], 2) for k in keys},
          "points", result["n_points"], "match rms", f"{rms_all:.1e}", "at bound", bound_all)


if __name__ == "__main__":
    main()
