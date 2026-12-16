"""Chain posteriors against the Gaussian of the exact JAX Hessian at the minimizer, in 2D.

For every chain folder (default: the chains of ``compare_errors.py``), at the minimizer best
fit, ``Fitter.estimate_mle_errors()`` (default ``auto`` = exact JAX Hessian with the flat-prior
curvature) gives the covariance of (Delta2_star, n_star) and of the sampled (As, ns). The
ellipses (68% and 95%, 2D) are drawn over the chain's 68/95% contours.

    python scripts/validation/hessian_errors/ellipses.py [--out DIR] [label=folder ...]

Output: ``ellipses.npz`` (the centres and covariances; re-plots without recomputing when it
exists), ``ellipses_star.png`` and ``ellipses_As_ns.png`` in ``--out``.
"""
import argparse
import os

import numpy as np

from compare_errors import S, default_chains

PAIRS = {"star": ("Delta2_star", "n_star"), "As_ns": ("As", "ns")}
LABELS = {"Delta2_star": r"$\Delta^2_\star$", "n_star": r"$n_\star$", "As": r"$A_s\,[10^{-9}]$", "ns": r"$n_s$"}
SCALE = {"As": 1e9}
LEVELS_2D = (2.30, 6.18)  # Delta chi2 of 68% and 95% in 2D


def hessian_gaussians(folder):
    from cup1d.inference.analysis import Analysis

    fitter = Analysis.from_results(os.path.join(folder, "minimizer_results.npy")).fitter
    if fitter.numerical_backend != "jax":
        fitter.set_numerical_backend("jax")
    fitter.estimate_mle_errors()
    out = {"method": fitter.mle_error_method,
           "star_mean": np.array([fitter.mle_cosmo["Delta2_star"], fitter.mle_cosmo["n_star"]]),
           "star_cov": np.asarray(fitter.mle_cosmo_covariance)[:2, :2]}
    names = list(fitter.like.free_params)
    index = [names.index("As"), names.index("ns")]
    out["As_ns_mean"] = np.array([fitter.mle["As"]["value"], fitter.mle["ns"]["value"]])
    out["As_ns_cov"] = np.asarray(fitter.mle_covariance)[np.ix_(index, index)]
    return out


def chain_columns(folder):
    from cup1d.postprocessing.posterior.samples import PosteriorSamples

    samples = PosteriorSamples.from_cup1d_folder(folder)
    return {name: np.asarray(samples.column(name), dtype=float) for pair in PAIRS.values() for name in pair}


def density_levels(h, fractions=(0.95, 0.68)):
    flat = np.sort(h.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    return [flat[np.searchsorted(cumulative, f)] for f in fractions]


def ellipse(mean, cov, dchi2, n=200):
    values, vectors = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(t), np.sin(t)])
    return mean[:, None] + vectors @ (np.sqrt(np.clip(values, 0, None) * dchi2)[:, None] * circle)


def plot(results, chains, pair_key, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter

    xname, yname = PAIRS[pair_key]
    sx, sy = SCALE.get(xname, 1.0), SCALE.get(yname, 1.0)
    labels = list(results)
    ncol = 4
    nrow = int(np.ceil(len(labels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow), squeeze=False)
    for ax, label in zip(axes.ravel(), labels):
        x, y = chains[label][xname] * sx, chains[label][yname] * sy
        good = np.isfinite(x) & np.isfinite(y)
        x, y = x[good], y[good]
        h, xe, ye = np.histogram2d(x, y, bins=60)
        h = gaussian_filter(h, 1.2)
        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
        levels = density_levels(h)
        ax.contourf(xc, yc, h.T, levels=[levels[0], levels[1], h.max()], colors=["#9ecae1", "#3182bd"], alpha=0.8)
        mean = results[label][f"{pair_key}_mean"] * np.array([sx, sy])
        cov = results[label][f"{pair_key}_cov"] * np.outer([sx, sy], [sx, sy])
        for dchi2, style in zip(LEVELS_2D, ("-", "--")):
            e = ellipse(mean, cov, dchi2)
            ax.plot(e[0], e[1], color="#d62728", ls=style, lw=1.4)
        ax.plot(*mean, "x", color="#d62728", ms=6)
        ax.plot(np.mean(x), np.mean(y), "+", color="k", ms=7)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(LABELS[xname])
        ax.set_ylabel(LABELS[yname])
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(labels):]:
        ax.axis("off")
    fig.suptitle("chain 68/95% (blue) vs exact-Hessian Gaussian at the minimizer, 68% solid / 95% dashed (red);"
                 " x minimizer, + chain mean", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=f"{S}/hessian_errors")
    parser.add_argument("chains", nargs="*", help="label=folder (default: the chains of compare_errors.py)")
    arguments = parser.parse_args()
    folders = dict(c.split("=", 1) for c in arguments.chains) if arguments.chains else default_chains()
    os.makedirs(arguments.out, exist_ok=True)
    store = os.path.join(arguments.out, "ellipses.npz")
    results = {}
    if os.path.exists(store):
        saved = np.load(store, allow_pickle=True)["results"].item()
        results.update({k: v for k, v in saved.items() if k in folders})
    chains = {}
    for label, folder in folders.items():
        print(f"== {label}", flush=True)
        try:
            if label not in results:
                results[label] = hessian_gaussians(folder)
                np.savez(store, results=np.array(results, dtype=object))
            chains[label] = chain_columns(folder)
        except Exception as error:  # report and go on with the next chain
            print(f"   failed: {error!r}", flush=True)
            results.pop(label, None)
    results = {k: results[k] for k in folders if k in results and k in chains}
    for key in PAIRS:
        plot(results, chains, key, os.path.join(arguments.out, f"ellipses_{key}.png"))
    print(f"wrote {arguments.out}/ellipses_*.png", flush=True)


if __name__ == "__main__":
    main()
