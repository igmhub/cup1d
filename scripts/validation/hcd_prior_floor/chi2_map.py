"""How much does the chi2 care about one HCD amplitude across its prior range?

Left, middle: chain samples in (u, Delta2_star) and (u, n_star), coloured by chi2 - chi2_best (flat prior in u,
so chi2 = -2 ln P up to a constant). Right: chi2 - chi2_best against u: slice through the best fit (only u moves),
and from the chain, the lowest and the median chi2 in bins of u (lowest: an approximate profile, the other
parameters re-adjusted). The dotted line is A = A_det (Delta chi2 = 1, detectability.py).

    python chi2_map.py <chain_folder> [parameter] [A_det] [out.png] [profile.npz]

With a profile (profile_hcd.py: the other parameters re-minimized at each fixed u), its points are drawn too:
red, in all panels.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from cup1d import Analysis
from cup1d.postprocessing.labels import parameter_label
from cup1d.postprocessing.posterior.samples import PosteriorSamples
from cup1d.utils.otypes import SOFT_FLOOR


def main():
    folder = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "HCD_damp1_0"
    a_det = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0e-2
    out = sys.argv[4] if len(sys.argv) > 4 else f"{folder}/chi2_map_{name}.png"

    samples = PosteriorSamples.from_cup1d_folder(folder, blinded=True)
    chi2 = 2 * np.asarray(samples.minuslogpost)
    u = samples.column(name)
    low, high = samples.bounds[name]

    fitter = Analysis.from_results(folder + "/minimizer_results.npy").fitter
    index = list(fitter.like.free_param_names).index(name)
    centre = np.asarray(fitter.mle_cube, float)
    grid = np.linspace(1e-6, 1 - 1e-6, 60)
    points = np.repeat(centre[None], len(grid), axis=0)
    points[:, index] = grid
    slice_chi2 = -2 * np.array([row[0] for row in fitter.log_prob_and_blobs_batch(points)])
    best = -2 * float(fitter.log_prob_and_blobs_batch(centre[None])[0][0])
    u_grid = low + grid * (high - low)
    print(f"best-fit chi2 {best:.2f}, best-fit {name} u = {low + centre[index] * (high - low):.2f}")
    print("slice chi2 - best at u =", ", ".join(f"{x:.1f}: {y - best:+.2f}" for x, y in zip(u_grid[::6], slice_chi2[::6])))

    delta = chi2 - best
    order = np.argsort(-delta)  # low chi2 drawn on top
    sub = order[:: max(1, len(order) // 40000)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    for ax, star in zip(axes[:2], ("Delta2_star", "n_star")):
        sc = ax.scatter(u[sub], samples.column(star)[sub], c=delta[sub], s=2, cmap="viridis_r",
                        vmin=np.percentile(delta, 1), vmax=np.percentile(delta, 95), rasterized=True)
        ax.set_ylabel(samples.label_of(star) + " (blinded)")
    fig.colorbar(sc, ax=axes[:2], label=r"$\chi^2 - \chi^2_{\rm best}$ of the sample", shrink=0.9)

    edges = np.linspace(low, high, 25)
    centres = 0.5 * (edges[1:] + edges[:-1])
    which = np.digitize(u, edges) - 1
    lowest = np.array([delta[which == i].min() if np.any(which == i) else np.nan for i in range(len(centres))])
    median = np.array([np.median(delta[which == i]) if np.sum(which == i) > 20 else np.nan for i in range(len(centres))])
    ax = axes[2]
    ax.plot(u_grid, slice_chi2 - best, "k-", label="slice through the best fit")
    ax.plot(centres, lowest, "o-", color="C0", label="chain: lowest in bin (≈ profile)")
    ax.plot(centres, median, "s--", color="C1", label="chain: median in bin")
    ax.set_ylim(-1, max(12, np.nanmax(median) + 3))
    ax.set_ylabel(r"$\chi^2 - \chi^2_{\rm best}$")
    ax.legend(fontsize=9, loc="upper left")
    u_det = np.log(a_det + SOFT_FLOOR)
    for ax in axes:
        ax.set_xlabel(parameter_label(name) + r"  [$u = \ln(A + 10^{-3})$]")
        ax.axvline(u_det, color="0.4", ls=":", lw=1)
        ax.set_xlim(low, high)
    axes[2].text(u_det, axes[2].get_ylim()[1] * 0.95, r" $A_{\rm det}$", va="top", fontsize=9, color="0.3")
    if len(sys.argv) > 5:
        prof = np.load(sys.argv[5])
        axes[0].plot(prof["u"], prof["Delta2_star"], "o-", color="red", ms=4, lw=1, label="profile")
        axes[1].plot(prof["u"], prof["n_star"], "o-", color="red", ms=4, lw=1, label="profile")
        axes[2].plot(prof["u"], prof["delta_chi2"], "o-", color="red", label="profile (others re-minimized)")
        axes[2].plot([prof["u_best"]], [0], "*", color="red", ms=12)
        axes[2].legend(fontsize=9, loc="upper left")
        axes[0].legend(fontsize=9, loc="lower left")
    fig.savefig(out, dpi=110)
    print("wrote", out)
    for i in range(0, len(centres), 3):
        print(f"u {centres[i]:5.2f} (A {np.exp(centres[i]) - SOFT_FLOOR:.4f}): lowest {lowest[i]:+.2f}, median {median[i]:+.2f}, "
              f"posterior fraction {np.mean(which == i) * 1:.3f}")


if __name__ == "__main__":
    main()
