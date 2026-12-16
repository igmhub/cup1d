"""Stages 1-3: compare minimizer fits and chains of several runs.

Each run is a ``chain_N`` folder (``minimizer_results.npy`` and, after
sampling, ``blobs.npy``/``lnprob.npy``). For every run it prints the minimum
chi2 (with analytic marginalization: of the conditional best fit of the
marginalized coefficients), Delta2_star and n_star at the best fit, and the
chain medians and 68% intervals, with the shifts with respect to the first run
in units of its posterior width. All values are the stored (blinded) ones, so
only their differences are meaningful. Optionally writes a figure overlaying
the 1D star posteriors.

Usage (from the cup1d repository)::

    python scripts/validation/hcd_analytic_marg/compare.py \
        log=<.../global_opt/forest_mpg_gp/chain_1> \
        linear=<$SCRATCH/hcd_marg_validation/linear/.../chain_1> \
        marg=<$SCRATCH/hcd_marg_validation/marg/.../chain_1> --figure star.png
"""

import argparse
from pathlib import Path

import numpy as np

STAR = ("Delta2_star", "n_star")


def minimizer_summary(folder):
    from cup1d.inference import Analysis

    path = Path(folder) / "minimizer_results.npy"
    if not path.is_file():
        return None
    analysis = Analysis.from_results(path)
    fitter, like = analysis.fitter, analysis.like
    mle = {name: fitter.mle[name]["value"] if isinstance(fitter.mle[name], dict)
           else fitter.mle[name] for name in like.free_params}
    _, _, blob = like.get_log_like(mle, return_blob=True)
    chi2 = like.get_chi2(mle)
    return dict(chi2=chi2, n_free=len(like.free_params), star=dict(zip(STAR, blob[:2])))


def chain_summary(folder):
    from cup1d.postprocessing.posterior.samples import PosteriorSamples

    from cup1d.inference.derived import has_star_samples

    if not has_star_samples(folder):
        return None
    samples = PosteriorSamples.star_from_cup1d_folder(folder)
    return {name: samples.quantiles(name) for name in STAR} | {"samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="label=chain_N folder (the first is the reference)")
    parser.add_argument("--figure", default=None, help="write the 1D star posteriors here")
    opts = parser.parse_args()
    runs = dict(run.split("=", 1) for run in opts.runs)

    fits = {label: minimizer_summary(folder) for label, folder in runs.items()}
    chains = {label: chain_summary(folder) for label, folder in runs.items()}
    ref = next(iter(runs))

    print("\n## Minimizer (stored, blinded star values)")
    print(f"{'run':>10} {'n_free':>6} {'chi2':>9} {'Delta2_star':>12} {'n_star':>9}")
    for label, fit in fits.items():
        if fit is None:
            print(f"{label:>10}  (no minimizer result)")
            continue
        print(f"{label:>10} {fit['n_free']:>6d} {fit['chi2']:>9.2f} "
              f"{fit['star']['Delta2_star']:>12.4f} {fit['star']['n_star']:>9.4f}")

    if chains.get(ref) is not None:
        print("\n## Chains: median, 68% interval, shift of the median in units of the "
              f"reference ({ref}) half width")
        for name in STAR:
            lo, mid, hi = chains[ref][name]
            half = 0.5 * (hi - lo)
            for label, chain in chains.items():
                if chain is None:
                    continue
                q = chain[name]
                print(f"{name:>12} {label:>10}: {q[1]:.4f} [{q[0]:.4f}, {q[2]:.4f}] "
                      f"width ratio {(q[2] - q[0]) / (hi - lo):.2f}, "
                      f"shift {(q[1] - mid) / half:+.2f} sigma")

    if opts.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for label, chain in chains.items():
            if chain is None:
                continue
            for ax, name in zip(axes, STAR):
                values = chain["samples"].column(name)
                weights = getattr(chain["samples"], "weights", None)
                ax.hist(values, bins=50, weights=weights, density=True, histtype="step", label=label)
                ax.set_xlabel(f"{name} (stored)")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(opts.figure, dpi=150)
        print(f"wrote {opts.figure}")


if __name__ == "__main__":
    main()
