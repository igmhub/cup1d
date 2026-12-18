"""Phase 4 of docs/plan_arinyo_direct_fit.md: arinyo_direct vs forest_mpg_gp on real data.

For one data set, compares:

- forest_mpg_gp: the chain (``derived.npz``: blinded Delta2_star, n_star and
  the Arinyo coefficients derived from the GP at every sample) and its best fit;
- arinyo_direct: the best fit of the configured minimizer and, when present,
  that of the second start (``second_start.py``), each with a Gaussian of the
  exact JAX Hessian (draws in the unit cube, clipped to the priors, pushed
  through the derived-quantity model).

Writes ``compare_<tag>.npz`` / ``.json`` and two figures (blinded
Delta2_star-n_star plane; Arinyo histories vs the training range) in ``--out``.
Every Delta2_star / n_star handled here is blinded (``derived_quantities``).

Usage (login node, CPU)::

    JAX_PLATFORMS=cpu python scripts/validation/arinyo_direct/compare_data.py hires \\
        --forest_chain $OUT/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_3 \\
        --direct $OUT/DESIY1_QMLE3__Karacayli2022/arinyo_direct/arinyo_direct/chain_1 \\
        --second $SCRATCH/arinyo_direct/phase4/second_start_arinyo_direct.json
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cup1d import Analysis  # noqa: E402
from cup1d.inference.derived import arinyo_samples, derived_quantities, load_derived  # noqa: E402
from cup1d.postprocessing.posterior.arinyo import (  # noqa: E402
    arinyo_bands,
    load_training_arinyo,
    plot_arinyo_histories,
)

REF_NAMES = ("bias", "bias_eta", "beta")


def laplace_derived(fitter, cube, covariance, n=2000, seed=0):
    """Derived quantities at ``cube`` and at Gaussian draws of the Hessian covariance."""
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(cube, covariance, size=n, method="eigh")
    draws = np.clip(draws, 0.0, 1.0)
    best = derived_quantities(fitter, np.asarray(cube, dtype=float)[None, None, :], log=lambda *a: None)
    sample = derived_quantities(fitter, draws[None], log=lambda *a: None)
    return best, sample


def summary(derived, best=None):
    """Bands (data z and z_ref) and z_ref numbers of a set of derived samples."""
    samples = arinyo_samples(derived)
    ref = arinyo_samples(derived, reference=True)
    out = {"bands": arinyo_bands(samples), "bands_ref": arinyo_bands(ref) if ref else None,
           "star": np.stack([np.ravel(derived["Delta2_star"]), np.ravel(derived["n_star"])], axis=1)}
    out["ref"] = {}
    for name in REF_NAMES:
        values = np.ravel(derived[name + "_ref"])
        lo, mid, hi = np.percentile(values, [16, 50, 84])
        out["ref"][name] = {"median": float(mid), "lo": float(lo), "hi": float(hi)}
    if best is not None:
        out["best_star"] = [float(np.ravel(best["Delta2_star"])[0]), float(np.ravel(best["n_star"])[0])]
        out["best_ref"] = {name: float(np.ravel(best[name + "_ref"])[0]) for name in REF_NAMES}
    return out


def ellipse(ax, points, center, color, label, ls="-"):
    """68 and 95% ellipses of the covariance of ``points`` (N, 2), centred on the best fit."""
    mean, cov = np.asarray(center, dtype=float), np.cov(points.T)
    values, vectors = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(t), np.sin(t)])
    for level, lw in ((2.30, 1.8), (6.18, 1.0)):
        curve = vectors @ (np.sqrt(level * values)[:, None] * circle) + mean[:, None]
        ax.plot(curve[0], curve[1], color=color, ls=ls, lw=lw, label=label if lw > 1.5 else None)


def chain_contours(ax, points, color, label):
    from scipy.ndimage import gaussian_filter

    h, xe, ye = np.histogram2d(points[:, 0], points[:, 1], bins=60)
    h = gaussian_filter(h, 1.2)
    flat = np.sort(h.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    levels = [flat[np.searchsorted(cum, q)] for q in (0.95, 0.68)]
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    ax.contourf(xc, yc, h.T, levels=[levels[0], levels[1], h.max()], colors=[color, color], alpha=0.25)
    ax.contour(xc, yc, h.T, levels=levels, colors=color, linewidths=1.2)
    ax.plot([], [], color=color, lw=6, alpha=0.4, label=label)


def run(tag, forest_chain, direct, second, out_dir, n_chain=40000, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    result = {"tag": tag}

    # forest_mpg chain: thinned derived samples
    chain = load_derived(str(forest_chain))
    n_tot = np.size(chain["Delta2_star"])
    pick = rng.choice(n_tot, size=min(n_chain, n_tot), replace=False)
    thin = {k: (np.asarray(v).reshape((n_tot,) + np.shape(v)[2:])[pick][None]
                if np.ndim(v) >= 2 and np.shape(v)[:2] == np.shape(chain["Delta2_star"]) else v)
            for k, v in chain.items()}
    forest_chain_sum = summary(thin)

    # forest_mpg best fit
    forest = Analysis.from_results(str(Path(forest_chain) / "minimizer_results.npy"))
    forest.fitter.set_numerical_backend("jax")
    f_best = derived_quantities(forest.fitter, np.asarray(forest.fitter.mle_cube)[None, None], log=lambda *a: None)
    forest_best = summary(f_best, f_best)
    result["forest_chi2"] = float(forest.fitter.mle_chi2)
    result["forest_nfree"] = len(forest.like.free_params)
    del forest

    # arinyo_direct best fits
    analysis = Analysis.from_results(str(Path(direct) / "minimizer_results.npy"))
    fitter = analysis.fitter
    fitter.set_numerical_backend("jax")
    result["direct_chi2"] = float(fitter.mle_chi2)
    result["direct_nfree"] = len(fitter.like.free_params)
    result["ndata"] = int(analysis.like.ndeg + len(fitter.like.free_params)) if hasattr(analysis.like, "ndeg") else None
    best, sample = laplace_derived(fitter, fitter.mle_cube, fitter.mle_covariance_cube)
    direct_sum = summary(sample, best)
    result["direct_sigma"] = [float(fitter.mle_cosmo_errors["Delta2_star"]), float(fitter.mle_cosmo_errors["n_star"])]
    result["direct_rho"] = float(fitter.mle_cosmo_correlation[0, 1])
    names = list(fitter.like.free_params)
    result["direct_arinyo_params"] = {
        n: float(fitter.value_from_cube(n, fitter.mle_cube[i])) for i, n in enumerate(names)
        if n.rsplit("_", 1)[0] in ("bias", "bias_eta", "q1", "q2", "kvav", "av", "bv", "kp")}
    second_sum = None
    if second is not None and Path(second).is_file():
        s = json.loads(Path(second).read_text())
        if s["names"] != names:
            raise ValueError("second start has other free parameters")
        b2, s2 = laplace_derived(fitter, np.asarray(s["mle_cube"]), np.asarray(s["covariance_cube"]))
        second_sum = summary(s2, b2)
        result["second_chi2"] = s["chi2_fit"]
        result["second_chi2_start"] = s["chi2_start"]
        result["second_sigma"] = [s["sigma_Delta2_star"], s["sigma_n_star"]]
        result["second_rho"] = s["rho_star"]
        result["second_vs_first_cube"] = float(np.max(np.abs(np.asarray(s["mle_cube"]) - fitter.mle_cube)))

    entries = [("forest_mpg chain", forest_chain_sum, "C0"), ("arinyo_direct (best fit + Hessian)", direct_sum, "C3")]
    if second_sum is not None:
        entries.append(("arinyo_direct, 2nd start", second_sum, "C2"))

    # blinded star plane
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    chain_contours(ax, forest_chain_sum["star"], "C0", "forest_mpg chain")
    ax.plot(*forest_best["best_star"], "o", color="C0", mec="k", ms=7, label="forest_mpg best fit")
    ellipse(ax, direct_sum["star"], direct_sum["best_star"], "C3", "arinyo_direct (Hessian)")
    ax.plot(*direct_sum["best_star"], "*", color="C3", mec="k", ms=13, label="arinyo_direct best fit")
    if second_sum is not None:
        ellipse(ax, second_sum["star"], second_sum["best_star"], "C2", "arinyo_direct, 2nd start", ls="--")
        ax.plot(*second_sum["best_star"], "D", color="C2", mec="k", ms=7)
    ax.set_xlabel(r"$\Delta^2_\star$ (blinded)")
    ax.set_ylabel(r"$n_\star$ (blinded)")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(tag)
    fig.tight_layout()
    fig.savefig(out_dir / f"star_{tag}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Arinyo histories
    posteriors = [{"label": "forest_mpg chain (GP-derived)", "color": "C0", "bands": forest_chain_sum["bands"],
                   "bands_ref": forest_chain_sum["bands_ref"]},
                  {"label": "arinyo_direct (Hessian)", "color": "C3", "bands": direct_sum["bands"],
                   "bands_ref": direct_sum["bands_ref"]}]
    if second_sum is not None:
        posteriors.append({"label": "arinyo_direct, 2nd start", "color": "C2", "bands": second_sum["bands"],
                           "bands_ref": second_sum["bands_ref"], "style": "points"})
    fig = plot_arinyo_histories(posteriors, training=load_training_arinyo(), title=tag)
    fig.savefig(out_dir / f"arinyo_{tag}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # numbers (star only as differences to the forest_mpg chain median)
    med = np.median(forest_chain_sum["star"], axis=0)
    sig = np.std(forest_chain_sum["star"], axis=0)
    result["forest_chain_sigma"] = sig.tolist()
    result["d_star_vs_forest_chain"] = {}
    for label, entry, _ in entries + [("forest_mpg best fit", forest_best, "C0")]:
        point = entry.get("best_star", med)
        result["d_star_vs_forest_chain"][label] = (np.asarray(point) - med).tolist()
    result["ref"] = {label: {"best": entry.get("best_ref"), "band": entry["ref"]}
                     for label, entry, _ in entries + [("forest_mpg best fit", forest_best, "C0")]}
    (out_dir / f"compare_{tag}.json").write_text(json.dumps(result, indent=1))
    np.savez(out_dir / f"compare_{tag}.npz", forest_star=forest_chain_sum["star"], direct_star=direct_sum["star"],
             **({"second_star": second_sum["star"]} if second_sum is not None else {}))
    log(json.dumps({k: v for k, v in result.items() if k != "direct_arinyo_params"}, indent=1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tag")
    parser.add_argument("--forest_chain", required=True)
    parser.add_argument("--direct", required=True)
    parser.add_argument("--second", default=None)
    parser.add_argument("--out", default=os.path.join(os.environ.get("SCRATCH", "."), "arinyo_direct", "compare"))
    a = parser.parse_args()
    run(a.tag, a.forest_chain, a.direct, a.second, a.out)


if __name__ == "__main__":
    main()
