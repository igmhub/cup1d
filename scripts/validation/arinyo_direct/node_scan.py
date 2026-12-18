"""Node scan of the arinyo_direct histories on data: one fit per node set, started at a previous best fit.

Node groups (user decision 2026-12-18): ``bias`` and ``bias_eta`` share one
number of nodes; ``q1, q2, kvav, av, bv`` share another; ``kp`` has its own.
Nodes are geometric between z_min and z_max (``update_cm2026_derived``).

The fit starts at ``--start``: a previous scan result (``node_scan_*.json``) or a
``minimizer_results.npy`` of an arinyo_direct fit with any node set. Every
non-Arinyo parameter is copied; the new Arinyo histories are fitted (least
squares, sampled space) to the start's histories on a fine z grid. Without
``--start``, the configured IC and the training medians. Then the minimizer of
the configuration (JAX) and errors from the exact JAX Hessian.

Writes ``node_scan_<tag>_b<nb>_o<no>_k<nk>.json``: chi2, number of free
parameters, the unit-cube best fit and its Hessian covariance, the physical
best fit of the non-cosmological parameters, blinded Delta2_star and n_star
(``derived_quantities``), and the Arinyo histories on the fine grid (the start
of the next fit). As and ns are not stored.

Usage (login node, CPU)::

    JAX_PLATFORMS=cpu python scripts/validation/arinyo_direct/node_scan.py --nodes 4 4 4 \\
        --config configs/hires/variations/arinyo_direct.yaml --tag dr1_hires \\
        --start $OUT/DESIY1_QMLE3__Karacayli2022/arinyo_direct/arinyo_direct/chain_1/minimizer_results.npy
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from synthetic_validation import fit_histories_to  # noqa: E402

from cup1d import Analysis, Args  # noqa: E402
from cup1d.emulator.arinyo_direct import ARINYO_LABELS  # noqa: E402
from cup1d.inference.derived import derived_quantities  # noqa: E402

GROUPS = {"b": ("bias", "bias_eta"), "o": ("q1", "q2", "kvav", "av", "bv"), "k": ("kp",)}
Z_FINE = np.linspace(2.2, 4.2, 41)
COSMO = ("As", "ns", "nrun")


def node_overrides(nb, no, nk):
    counts = {"b": nb, "o": no, "k": nk}
    return {f"n_{name}": int(counts[group]) for group, names in GROUPS.items() for name in names}


def histories(like, point, z=Z_FINE):
    model = like.theory.model_igm.models["A_model"]
    return {name: np.asarray(model.get_arinyo(name, z, point), dtype=float) for name in ARINYO_LABELS}


def load_start(path):
    """(physical point without the Arinyo families, Arinyo histories on Z_FINE, scan result or None).

    A ``minimizer_results.npy`` is read with the parameter bounds saved in it
    (not ``Analysis.from_results``: results saved with ``fid_arinyo.flat_priors:
    {}`` pick up the current default priors there, and their unit-cube best fit
    then maps to another physical point), and its histories are evaluated with
    an :class:`ArinyoHistories` built from its frozen ``fid_arinyo``.
    """
    from cup1d.models.arinyo import ArinyoHistories

    path = Path(path)
    if path.suffix == ".json":
        r = json.loads(path.read_text())
        point = {k: v for k, v in r["point"].items() if k.rsplit("_", 1)[0] not in ARINYO_LABELS}
        return point, {k: np.asarray(v) for k, v in r["histories"].items()}, r
    r = np.load(path, allow_pickle=True).item()
    names, bounds = r["parameter_names"], r["parameter_bounds"]
    cube = np.asarray(r["fit"]["mle_cube"], dtype=float)
    physical = {n: bounds[n][0] + c * (bounds[n][1] - bounds[n][0]) for n, c in zip(names, cube)}
    pars = dict(r["config"]["fid_arinyo"])
    model = ArinyoHistories(names, pars)
    arinyo = {name: np.asarray(model.get_arinyo(name, Z_FINE, physical), dtype=float) for name in ARINYO_LABELS}
    point = {k: v for k, v in physical.items() if k.rsplit("_", 1)[0] not in ARINYO_LABELS}
    return point, arinyo, None


def run(config, nodes, tag, start, out_dir, log=print):
    nb, no, nk = nodes
    args = Args.from_yaml(config, verbose=False, fid_arinyo=node_overrides(nb, no, nk))
    args.numerical_backend = "numpy"
    analysis = Analysis(args, create_output=False)
    like, fitter = analysis.like, analysis.fitter
    names = list(like.free_params)
    point0 = {n: like.free_params[n]["value"] for n in names}
    start_info = "IC + training medians"
    if start is not None:
        point, arinyo, previous = load_start(start)
        for name in names:
            if name in point:
                point0[name] = point[name]
        point0.update(fit_histories_to(like.theory.model_igm.models["A_model"], Z_FINE, arinyo, names))
        if previous is not None:  # As, ns: not stored physically; from the cube and the saved bounds
            bounds = previous["cosmo_bounds"]
            for n, c in zip(previous["names"], previous["mle_cube"]):
                if n in COSMO and n in names:
                    point0[n] = bounds[n][0] + c * (bounds[n][1] - bounds[n][0])
        start_info = str(start)
    fitter.set_numerical_backend("jax")
    if fitter.numerical_backend != "jax":
        raise RuntimeError("JAX backend needed for the exact Hessian")
    cube = np.asarray(fitter.point_to_unit_cube(point0), dtype=float)
    outside = [n for n, c in zip(names, cube) if not 0 <= c <= 1]
    cube = np.clip(cube, 1e-4, 1 - 1e-4)
    chi2_start = float(fitter.get_chi2(cube))
    log(f"nodes b{nb} o{no} k{nk}: {len(names)} free, start chi2 {chi2_start:.2f} ({start_info}; clipped {outside})")
    t0 = time.time()
    fitter.run_minimizer(p0=cube)
    minutes = (time.time() - t0) / 60
    try:
        fitter.estimate_mle_errors(method="exact")
        hessian_note = None
    except ValueError as error:  # e.g. a negative curvature: not a local minimum
        hessian_note = str(error)
        log(f"exact Hessian failed: {error}")
    best_cube = np.asarray(fitter.mle_cube, dtype=float)
    best = dict(fitter.parameters_from_sampling_point(best_cube))
    derived = derived_quantities(fitter, best_cube[None, None], log=lambda *a: None)
    lo, hi = 1e-3, 1 - 1e-3
    result = {
        "config": str(config), "tag": tag, "nodes": {"biases": nb, "others": no, "kp": nk}, "start": start_info,
        "n_free": len(names), "names": names, "chi2_start": chi2_start, "chi2": float(fitter.mle_chi2),
        "minutes": minutes, "mle_cube": best_cube.tolist(),
        "hessian_failed": hessian_note,
        "covariance_cube": None if hessian_note else np.asarray(fitter.mle_covariance_cube, dtype=float).tolist(),
        "hessian_rank": None if hessian_note else int(fitter.mle_hessian_rank),
        "at_bounds": [n for n, c in zip(names, best_cube) if not lo < c < hi],
        "point": {n: float(v) for n, v in best.items() if n not in COSMO},
        "cosmo_bounds": {n: [float(like.free_params[n]["min_value"]), float(like.free_params[n]["max_value"])]
                         for n in names if n in COSMO},
        "Delta2_star_blinded": float(np.ravel(derived["Delta2_star"])[0]),
        "n_star_blinded": float(np.ravel(derived["n_star"])[0]),
        "sigma_Delta2_star": None if hessian_note else float(fitter.mle_cosmo_errors["Delta2_star"]),
        "sigma_n_star": None if hessian_note else float(fitter.mle_cosmo_errors["n_star"]),
        "rho_star": None if hessian_note else float(fitter.mle_cosmo_correlation[0, 1]),
        "ref": {k: float(np.ravel(derived[k + "_ref"])[0]) for k in ("bias", "bias_eta", "beta")},
        "z_fine": Z_FINE.tolist(), "histories": {k: v.tolist() for k, v in histories(like, best).items()},
    }
    out = Path(out_dir) / f"node_scan_{tag}_b{nb}_o{no}_k{nk}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    log(f"nodes b{nb} o{no} k{nk}: chi2 {chi2_start:.2f} -> {result['chi2']:.2f} ({minutes:.1f} min, "
        f"{len(names)} free, at bounds {result['at_bounds']}); wrote {out}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/hires/variations/arinyo_direct.yaml")
    parser.add_argument("--nodes", type=int, nargs=3, required=True, metavar=("BIASES", "OTHERS", "KP"))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--start", default=None)
    parser.add_argument("--out", default=os.path.join(os.environ.get("SCRATCH", "."), "arinyo_direct", "nodes"))
    a = parser.parse_args()
    run(a.config, a.nodes, a.tag, a.start, a.out)


if __name__ == "__main__":
    main()
