"""Delta2_star - n_star posteriors of several chains on one figure (68 and 95 per cent contours).

    python scripts/validation/posterior_width/compare_star.py out_stem "label=chain_dir" [...]

Reads each chain's derived.npz (blinded for data chains: all DESI data chains share the
same offsets, so they compare with each other, not with the published DR1 result).
Writes out_stem.png and out_stem.pdf, and prints median and sd of each.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from cup1d.postprocessing.posterior.stats import density_contours

COLORS = ("C0", "C1", "C2", "C3", "C4", "C5")


def main():
    out, *pairs = sys.argv[1:]
    fig = plt.figure(figsize=(7.5, 7.5))
    grid = fig.add_gridspec(2, 2, width_ratios=(4, 1.2), height_ratios=(1.2, 4), wspace=0.05, hspace=0.05)
    ax = fig.add_subplot(grid[1, 0])
    top = fig.add_subplot(grid[0, 0], sharex=ax)
    side = fig.add_subplot(grid[1, 1], sharey=ax)
    chains = []
    for pair, color in zip(pairs, COLORS):
        label, folder = pair.split("=", 1)
        d = np.load(f"{folder}/derived.npz")
        x, y = d["Delta2_star"].reshape(-1).astype(float), d["n_star"].reshape(-1).astype(float)
        chains.append((label, color, x, y))
    def span(values):
        low = min(np.percentile(v, 0.3) for v in values); high = max(np.percentile(v, 99.7) for v in values)
        pad = 0.05 * (high - low)
        return np.array([low - pad, high + pad])

    xr = span([c[2] for c in chains]); yr = span([c[3] for c in chains])
    for label, color, x, y in chains:
        w = np.ones_like(x)
        X, Y, H, levels = density_contours(x, y, w, ranges=[xr, yr])
        ax.contourf(X, Y, H, levels=levels, colors=[color], alpha=0.25)
        ax.contour(X, Y, H, levels=levels[:-1], colors=[color], linewidths=1.5)
        stats = (f"{label}: Delta2_star {np.median(x):.4f} +- {np.std(x):.4f}, "
                 f"n_star {np.median(y):.4f} +- {np.std(y):.4f}")
        print(stats)
        top.hist(x, bins=60, range=xr, density=True, histtype="step", color=color, lw=1.5)
        side.hist(y, bins=60, range=yr, density=True, histtype="step", color=color, lw=1.5,
                  orientation="horizontal")
        ax.plot([], [], color=color, lw=2,
                label=rf"{label}: $\sigma(\Delta^2_\star)$={np.std(x):.3f}, $\sigma(n_\star)$={np.std(y):.3f}")
    ax.set_xlim(xr); ax.set_ylim(yr)
    ax.set_xlabel(r"$\Delta^2_\star$ (blinded)", fontsize=15); ax.set_ylabel(r"$n_\star$ (blinded)", fontsize=15)
    fig.legend(*ax.get_legend_handles_labels(), fontsize=10, loc="upper center",
               bbox_to_anchor=(0.45, 0.02), ncol=1, frameon=False)
    for a in (top, side):
        a.tick_params(labelleft=False, labelbottom=False, left=False)
    top.set_yticks([]); side.set_xticks([])
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=150)
    print(f"wrote {out}.png/pdf")


if __name__ == "__main__":
    main()
