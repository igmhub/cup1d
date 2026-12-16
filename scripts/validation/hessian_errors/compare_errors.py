"""Errors at the minimizer (Hessian of -ln P) against the posterior widths of finished chains.

For every chain folder (``minimizer_results.npy`` + ``sampler_results.npy``, default: the
mock production chains of the Mock table), at the minimizer best fit, JAX backend:

- ``gn``: Gauss-Newton curvature from the exact JAX Jacobian (the baseline errors);
- ``exact``: exact Hessian of -ln P by automatic differentiation (adds the second-order
  residual term that Gauss-Newton drops);
- ``exact_noflat``: the same without the flat-prior curvature (12 in cube units, i.e. flat
  priors as Gaussians of the same variance);

against the chain: standard deviation and half the 16-84% range of Delta2_star, n_star and of
every free parameter, and the Delta2_star-n_star correlation. Star-parameter derivatives are
exact (JAX).

    python scripts/validation/hessian_errors/compare_errors.py [--out DIR] [label=folder ...]
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = "/pscratch/sd/j/jjchaves"
TAIL = "global_opt/forest_mpg_gp/chain_1"
METHODS = (("gn", "gauss_newton", True), ("exact", "exact", True), ("exact_noflat", "exact", False))


def default_chains():
    chains = {
        "mpg_central": f"{S}/mocks_dr1cont/mpg_central@DESIY1_QMLE3__mpg_central@Karacayli2022/{TAIL}",
        "mpg_seed": f"{S}/mocks_dr1cont/mpg_seed@DESIY1_QMLE3__mpg_seed@Karacayli2022/{TAIL}",
    }
    for name in ("chains_production.txt", "chains_frontier.txt"):
        for line in open(os.path.join(HERE, "..", "minimizer_lsq", name)):
            if line.strip():
                label, folder = line.split()
                chains[label] = folder
    return chains


def chain_widths(folder):
    from cup1d.postprocessing.posterior.samples import PosteriorSamples

    samples = PosteriorSamples.from_cup1d_folder(folder)
    out = {}
    for name in samples.names:
        x = np.asarray(samples.column(name), dtype=float)
        x = x[np.isfinite(x)]
        p16, p84 = np.percentile(x, [16, 84])
        out[name] = {"std": float(np.std(x)), "half68": float(0.5 * (p84 - p16)), "mean": float(np.mean(x))}
    d, n = samples.column("Delta2_star"), samples.column("n_star")
    out["corr"] = float(np.corrcoef(d, n)[0, 1])
    return out


def hessian_errors(folder):
    from cup1d.inference.analysis import Analysis

    analysis = Analysis.from_results(os.path.join(folder, "minimizer_results.npy"))
    fitter = analysis.fitter
    if fitter.numerical_backend != "jax":
        fitter.set_numerical_backend("jax")
    out = {}
    for key, method, flat in METHODS:
        start = time.time()
        try:
            fitter.estimate_mle_errors(method=method, flat_prior_curvature=flat)
        except ValueError as error:
            out[key] = {"error": str(error)}
            continue
        sigma = np.sqrt(np.diag(fitter.mle_cosmo_covariance))
        out[key] = {"Delta2_star": float(sigma[0]), "n_star": float(sigma[1]),
                    "corr": float(fitter.mle_cosmo_correlation[0, 1]),
                    "params": {k: float(v) for k, v in fitter.mle_errors.items()},
                    "min_eigenvalue": float(np.linalg.eigvalsh(fitter.mle_hessian)[0]),
                    "seconds": time.time() - start}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=f"{S}/hessian_errors")
    parser.add_argument("chains", nargs="*", help="label=folder (default: the Mock table production chains)")
    arguments = parser.parse_args()
    chains = dict(c.split("=", 1) for c in arguments.chains) if arguments.chains else default_chains()
    os.makedirs(arguments.out, exist_ok=True)
    path = os.path.join(arguments.out, "errors.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    for label, folder in chains.items():
        if label in results:
            continue
        print(f"== {label}: {folder}", flush=True)
        try:
            row = {"folder": folder, "chain": chain_widths(folder), "hessian": hessian_errors(folder)}
        except Exception as error:  # report and go on with the next chain
            print(f"   failed: {error!r}", flush=True)
            continue
        results[label] = row
        c = row["chain"]
        for key, h in row["hessian"].items():
            if "error" in h:
                print(f"   {key}: {h['error']}", flush=True)
                continue
            print(f"   {key:13s} sigma/chain_std: Delta2_star {h['Delta2_star'] / c['Delta2_star']['std']:.3f}, "
                  f"n_star {h['n_star'] / c['n_star']['std']:.3f}; corr {h['corr']:+.2f} (chain {c['corr']:+.2f})",
                  flush=True)
        json.dump(results, open(path, "w"), indent=1)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
