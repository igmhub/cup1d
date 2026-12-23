"""Numbers of the recovery test for one chain: shifts from the truth, IGM histories, hull and prior edges.

    python scripts/validation/pressure_recovery/analyze.py EMULATOR/DATA [...]     (e.g. B_u0/mpg_reio)

Writes $SCRATCH/pressure_recovery/analysis/<emulator>__<data>.json and .npz (star samples, histories). DR1+hires stays
blinded: its Delta2_star and n_star are stored as sampled (blinded) and only differences between emulators may be shown.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # never the shared GPU of a login node
import matplotlib

matplotlib.use("Agg")
import numpy as np

from cup1d.emulator.hull import TrainingDomain
from cup1d.inference import Analysis
from cup1d.postprocessing.posterior import histories
from cup1d.postprocessing.posterior.plotter import PosteriorPlotter

S = Path(os.environ["SCRATCH"])
OUT = S / "pressure_recovery" / "analysis"
STAR = ("Delta2_star", "n_star")


def main(run):
    folder = S / "out_DESI_DR1" / "pressure_recovery" / run / "chain_1"
    derived = np.load(folder / "derived.npz")
    chain = np.load(folder / "chain.npy", mmap_mode="r")
    result = np.load(folder / "sampler_results.npy", allow_pickle=True).item()
    names = list(result["parameter_names"])
    truth = result["truth"]
    star = np.stack([derived[n] for n in STAR], axis=-1)  # (step, walker, 2)
    flat = star.reshape(-1, 2)
    good = np.isfinite(flat).all(1)
    assert good.all(), f"{run}: {(~good).sum()} non-finite samples"
    mean, std, cov = flat.mean(0), flat.std(0), np.cov(flat.T)
    half = len(star) // 2
    drift = (star[:half].mean((0, 1)) - star[half:].mean((0, 1))) / std
    out = {"run": run, "mean": mean.tolist(), "std": std.tolist(), "corr": float(cov[0, 1] / std.prod()),
           "halves": drift.tolist(), "steps_over_tau": float(result["sampler_diagnostics"]["steps_over_tau"]),
           "fit": float(result["fit"]["mle_chi2"]), "blinding": {k: float(v) for k, v in result["blinding"].items()}}
    if truth:
        delta = mean - [float(truth[n]) for n in STAR]
        out["shift"] = delta.tolist()
        out["distance2"] = float(delta @ np.linalg.solve(cov, delta))  # 2D, own covariance

    # nodes and nuisance parameters: posterior mass in the outer 2% of the prior at each side (2% if flat)
    out["edges"] = {n: [float((chain[:, :, i] < 0.02).mean()), float((chain[:, :, i] > 0.98).mean())]
                    for i, n in enumerate(names)}
    out["prior_fraction"] = {n: float(chain[:, :, i].std() * np.sqrt(12)) for i, n in enumerate(names)}

    # hull: samples outside the training points themselves (0% margin) in each 2D projection, at any redshift
    analysis = Analysis.from_results(str(folder / "sampler_results.npy"))
    suite = analysis.fitter.like.theory.hull_suite
    z = derived["z"]
    pick = np.random.default_rng(0).choice(flat.shape[0], 20000, replace=False)
    hull = {}
    strict, wide = TrainingDomain(suite, z, margin=0.0), TrainingDomain(suite, z, margin=0.05)
    # derived.npz blinds Delta2_p and n_p with the offsets of the star parameters: removed for the hull test only
    offsets = {"Delta2_p": result["blinding"]["Delta2_star"], "n_p": result["blinding"]["n_star"]}
    points = np.stack([derived[n].reshape(-1, len(z))[pick] - offsets.get(n, 0.0) for n in strict.params], axis=-1)
    outside_any = np.zeros(len(pick), bool)
    for small, large in zip(strict.hull.hulls, wide.hull.hulls):
        pair = points[..., [small.dim0, small.dim1]].reshape(-1, 2)
        outside = ~np.concatenate([_inside(small, part) for part in np.array_split(pair, 40)]).reshape(len(pick), -1)
        beyond = ~np.concatenate([_inside(large, part) for part in np.array_split(pair, 40)]).reshape(len(pick), -1)
        key = f"{strict.params[small.dim0]}|{strict.params[small.dim1]}"
        hull[key] = {"any_z": float(outside.any(1).mean()), "by_z": outside.mean(0).tolist(),
                     "beyond_5pc": float(beyond.any(1).mean())}
        outside_any |= outside.any(1)
    out["hull"], out["outside_training_points"] = hull, float(outside_any.mean())

    # IGM histories at the redshifts of the simulation snapshots (mocks) or of the data
    plotter = PosteriorPlotter.from_analysis(analysis)
    true = plotter.truth
    zs = np.asarray(true["z"] if true is not None else z, float)
    zs = zs[(zs >= z.min() - 0.01) & (zs <= z.max() + 0.01)]
    columns = {k: np.asarray(v)[:: max(1, len(np.asarray(v)) // 20000)] for k, v in plotter.draws.columns().items()}
    bands = histories.igm_histories(plotter.igm, columns, zs)
    arrays = {"star": flat[pick], "z": zs}
    out["igm"] = {"z": zs.tolist()}
    for key in ("mF", "T0", "gamma", "kF_kms", "kF_filt_kms", "u0_eV_per_mp"):
        if key not in bands:
            continue
        m, s = bands[key].mean(0), bands[key].std(0)
        arrays[key + "_mean"], arrays[key + "_std"] = m, s
        row = {"mean": m.tolist(), "std": s.tolist()}
        if true is not None and key in true:
            order = [int(np.argmin(np.abs(np.asarray(true["z"]) - zz))) for zz in zs]
            t = np.asarray(true[key], float)[order]
            t = np.where(t == 0, np.nan, t)
            arrays[key + "_true"] = t
            row["true"], row["nsigma"] = t.tolist(), ((m - t) / s).tolist()
        out["igm"][key] = row
    OUT.mkdir(parents=True, exist_ok=True)
    name = run.replace("/", "__")
    np.savez(OUT / f"{name}.npz", **arrays)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    print("done", run, flush=True)


def _inside(hull, points):
    return np.all(points @ hull.eq.T + hull.eq2[:, 0] <= hull.tol, axis=1)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        main(item)
