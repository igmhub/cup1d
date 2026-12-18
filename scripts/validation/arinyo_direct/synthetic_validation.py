"""Phase 3 of docs/plan_arinyo_direct_fit.md: arinyo_direct on synthetic DR1 (+ hires) data.

Two noiseless synthetic data vectors on the measurement grids and covariance of
the chosen configuration (the data vector of the real-data analysis is
replaced in memory; no file is written there):

- ``exact``: the arinyo_direct model itself at a truth inside its family: the
  Arinyo histories fitted (least squares, sampled space) to the Arinyo fits of
  mpg_central (ForestFlow ``get_testing_data``), As and ns of the fiducial
  cosmology, contaminants and resolution at the starting values (IC file). The
  chi2 at the truth must vanish and the minimizer must find it.
- ``emulator``: forest_mpg_gp at its best fit (``--forest_results``,
  minimizer_results.npy of the forest_mpg run on the same data). The direct fit
  must find the GP's Arinyo coefficients and the same cosmology within its errors.
  The mean flux of the metal model differs (the forest fit's vs the Turner+24 fit).

The minimizer is that of the configuration (JAX backend; least squares, then the
Nelder-Mead check), errors from the exact JAX Hessian at the best fit (never
Gauss-Newton). Only differences fit - truth of Delta2_star and n_star are printed
(the truth of the emulator test is the blinded DR1 best fit).

Usage (login node, CPU, ~5-10 min each)::

    JAX_PLATFORMS=cpu python scripts/validation/arinyo_direct/synthetic_validation.py exact \\
        --config configs/hires/variations/arinyo_direct.yaml --out $SCRATCH/arinyo_direct/validation
    JAX_PLATFORMS=cpu python scripts/validation/arinyo_direct/synthetic_validation.py emulator \\
        --forest_results $OUT/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_3/minimizer_results.npy
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np

from cup1d import Analysis, Args
from cup1d.emulator.arinyo_direct import ARINYO_LABELS


def replace_data(like, predictions):
    """Replace the data vectors of ``like`` (in memory) by ``predictions`` (per data set, per z)."""
    for key, rows in predictions.items():
        data = like.data[key]
        if len(rows) != len(data.P1D_kms):
            raise ValueError(f"{key}: {len(rows)} predicted redshifts, {len(data.P1D_kms)} in the data")
        data.P1D_kms = [np.asarray(row, dtype=float).copy() for row in rows]
        if getattr(data, "full_P1D_kms", None) is not None:
            full = np.concatenate(data.P1D_kms)
            if full.shape != np.shape(data.full_P1D_kms):
                raise ValueError(f"{key}: full data vector has another layout")
            data.full_P1D_kms = full


def fit_histories_to(model, z, targets, names):
    """Coefficients of the arinyo_direct histories closest to ``targets[c](z)`` (sampled space)."""
    from scipy.optimize import least_squares

    out = {}
    for family in ARINYO_LABELS:
        params = [n for n in names if n.rsplit("_", 1)[0] == family]
        if not params:
            continue
        log = model.prop_coeffs[family + "_otype"] in ("exp", "exp_soft")
        target = np.log(np.abs(targets[family])) if log else np.asarray(targets[family])
        x0 = np.array([model.params[p]["value"] for p in params])

        def residual(x):
            value = model.get_arinyo(family, z, dict(zip(params, x)))
            return (np.log(np.abs(value)) if log else value) - target

        out.update(dict(zip(params, least_squares(residual, x0).x)))
    return out


def mpg_central_arinyo():
    from forestflow.archive import GadgetArchive3D

    snaps = [s for s in GadgetArchive3D().get_testing_data("mpg_central") if s["ind_rescaling"] == 0]
    snaps = sorted(snaps, key=lambda s: s["z"])
    z = np.array([s["z"] for s in snaps])
    return z, {name: np.array([s["arinyo_fixp3d"][name] for s in snaps]) for name in ARINYO_LABELS}


def star(like, point):
    """Unblinded Delta2_star, n_star of a physical point (used only in differences)."""
    return np.asarray(like.theory.get_star_params_for_parameters(point))[:2]


def arinyo_at(like, point, z):
    model = like.theory.model_igm.models["A_model"]
    return {name: np.asarray(model.get_arinyo(name, z, point), dtype=float) for name in ARINYO_LABELS}


def hessian_bands(fitter, z, n=2000, seed=0):
    """16/50/84% of the Arinyo histories from the Gaussian of the exact Hessian at the best fit."""
    rng = np.random.default_rng(seed)
    cov = fitter.mle_covariance_cube
    draws = rng.multivariate_normal(fitter.mle_cube, cov, size=n, method="eigh")
    draws = np.clip(draws, 0.0, 1.0)
    names = list(fitter.like.free_params)
    columns = {name: np.asarray(fitter.value_from_cube(name, draws[:, i])) for i, name in enumerate(names)}
    model = fitter.like.theory.model_igm.models["A_model"]
    return {name: np.percentile(model.get_arinyo(name, z, columns), [16, 50, 84], axis=0).tolist()
            for name in ARINYO_LABELS}


def run(kind, config, forest_results, out_dir, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = Args.from_yaml(config, verbose=False)
    args.numerical_backend = "numpy"
    analysis = Analysis(args, create_output=False)
    like, fitter = analysis.like, analysis.fitter
    names = list(like.free_params)
    start = {name: like.free_params[name]["value"] for name in names}
    z_emu = np.asarray(like._union_emulator_grid()[0], dtype=float)
    truth_arinyo = None
    if kind == "exact":
        z_sim, sim = mpg_central_arinyo()
        truth = dict(start)
        primordial = like.theory.fid_cosmo["cosmo"].get_primordial_params()
        truth["As"], truth["ns"] = float(primordial["As"]), float(primordial["ns"])
        truth.update(fit_histories_to(like.theory.model_igm.models["A_model"], z_sim, sim, names))
        predictions = like.get_p1d_kms(truth)[0]
        truth_arinyo = arinyo_at(like, truth, z_emu)
        star_truth = star(like, truth)
        extra = {"mpg_central_z": z_sim.tolist(), "mpg_central": {k: v.tolist() for k, v in sim.items()}}
    else:
        forest = Analysis.from_results(forest_results)
        f_fit = forest.fitter
        f_point = f_fit.parameters_from_sampling_point(f_fit.mle_cube)
        predictions = forest.like.get_p1d_kms(f_point, apply_hull=False)[0]
        emu_call = forest.like.theory.get_emulator_calls(z_emu, like_params=f_point, return_dkms_diMpc=False)
        gp = forest.like.theory.emulator.arinyo(emu_call)
        truth_arinyo = {name: np.asarray(gp[name], dtype=float) for name in ARINYO_LABELS}
        star_truth = star(forest.like, f_point)
        truth = {name: f_point[name] for name in names if name in f_point}
        extra = {"forest_results": str(forest_results), "forest_chi2_own_data": float(f_fit.mle_chi2),
                 "forest_mF": np.asarray(emu_call["mF"]).tolist()}
        del forest
    replace_data(like, predictions)
    fitter.set_numerical_backend("jax")
    if fitter.numerical_backend != "jax":
        raise RuntimeError("JAX backend needed for the exact Hessian")
    chi2_truth = None
    if kind == "exact":
        chi2_truth = float(fitter.get_chi2(fitter.point_to_unit_cube(truth)))
        log(f"chi2 at the truth: {chi2_truth:.3e}")
    p0 = fitter.sampling_point_from_parameters()
    chi2_start = float(fitter.get_chi2(p0))
    t0 = time.time()
    fitter.run_minimizer(p0=p0)
    minutes = (time.time() - t0) / 60
    chi2_fit = float(fitter.mle_chi2)
    fitter.estimate_mle_errors(method="exact")
    best = fitter.parameters_from_sampling_point(fitter.mle_cube)
    d_star = star(like, best) - star_truth
    sig = np.array([fitter.mle_cosmo_errors["Delta2_star"], fitter.mle_cosmo_errors["n_star"]])
    fit_arinyo = arinyo_at(like, best, z_emu)
    bands = hessian_bands(fitter, z_emu)
    errors = fitter.mle_errors
    pulls = {name: float((best[name] - truth[name]) / errors[name])
             for name in names if name in truth and np.isfinite(errors.get(name, np.inf)) and errors[name] > 0}
    result = {
        "kind": kind, "config": str(config), "n_free": len(names), "ndata": int(sum(len(r) for rows in predictions.values() for r in rows)),
        "chi2_truth": chi2_truth, "chi2_start": chi2_start, "chi2_fit": chi2_fit, "minutes": minutes,
        "d_Delta2_star": float(d_star[0]), "d_n_star": float(d_star[1]),
        "sigma_Delta2_star": float(sig[0]), "sigma_n_star": float(sig[1]),
        "shift_sigma": (d_star / sig).tolist(), "rho_star": float(fitter.mle_cosmo_correlation[0, 1]),
        "hessian_rank": int(fitter.mle_hessian_rank),
        "z": z_emu.tolist(), "truth_arinyo": {k: v.tolist() for k, v in truth_arinyo.items()},
        "fit_arinyo": {k: v.tolist() for k, v in fit_arinyo.items()}, "hessian_bands": bands,
        "pulls": pulls, "errors": {k: float(v) for k, v in errors.items()},
        "relative_errors_cosmo": {"As": float(errors["As"] / best["As"]), "ns": float(errors["ns"])},
        **extra,
    }
    path = out_dir / f"synthetic_{kind}_{Path(config).stem}.json"
    path.write_text(json.dumps(result, indent=1))
    log(f"{kind}: chi2 truth {chi2_truth}, start {chi2_start:.1f}, fit {chi2_fit:.3f} ({minutes:.1f} min); "
        f"fit - truth: Delta2_star {d_star[0]:+.4f} ({d_star[0] / sig[0]:+.2f} sigma, sigma {sig[0]:.4f}), "
        f"n_star {d_star[1]:+.4f} ({d_star[1] / sig[1]:+.2f} sigma, sigma {sig[1]:.4f}); wrote {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("kind", choices=("exact", "emulator"))
    parser.add_argument("--config", default="configs/hires/variations/arinyo_direct.yaml")
    parser.add_argument("--forest_results", default=None)
    parser.add_argument("--out", default=os.path.join(os.environ.get("SCRATCH", "."), "arinyo_direct", "validation"))
    arguments = parser.parse_args()
    if arguments.kind == "emulator" and arguments.forest_results is None:
        parser.error("emulator needs --forest_results")
    run(arguments.kind, arguments.config, arguments.forest_results, arguments.out)


if __name__ == "__main__":
    main()
