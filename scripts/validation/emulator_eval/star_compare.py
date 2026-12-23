"""Delta2_star - n_star posteriors of DR1+hires chains of several emulators, with the DR1 Gaussian (Chaves-Montero+26).

    python scripts/validation/emulator_eval/star_compare.py label=chain_folder [label=chain_folder ...] --out fig.png

Contours: 68 and 95% of each chain (derived.npz of the chain); DR1: 1 and 2 sigma of the published Gaussian
(cup1d.postprocessing.literature.gaussian_constraint). The chains are blinded when the configuration blinds
(offsets of sigma 0.05 in Delta2_star and 0.01 in n_star): their position against DR1 is shifted by the blinding,
their widths and shapes are not. Also prints the fraction of samples in the low-gamma_1 region (two-blob check).
"""
import argparse
from pathlib import Path

import numpy as np


def load(folder):
    folder = Path(folder)
    der = np.load(folder / "derived.npz")
    res = np.load(folder / "sampler_results.npy", allow_pickle=True).item()
    names = list(res["parameter_names"])
    chain = np.asarray(np.load(folder / "chain.npy", mmap_mode="r")).reshape(-1, len(names))
    return dict(D=np.asarray(der["Delta2_star"]).reshape(-1), n=np.asarray(der["n_star"]).reshape(-1),
                gamma_1=chain[:, names.index("gamma_1")] if "gamma_1" in names else None)


def contour_levels(H, fracs=(0.95, 0.68)):
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    return [h[np.searchsorted(c, f)] for f in fracs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("chains", nargs="+", help="label=chain_folder")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    from cup1d.postprocessing.literature import gaussian_constraint

    runs = {c.split("=", 1)[0]: load(c.split("=", 1)[1]) for c in a.chains}
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    g = gaussian_constraint("gaussian_chi2_DESI_DR1")
    # ranges: every chain's 0.2-99.8% interval and DR1's 3 sigma
    lo = lambda q, k, s: min([np.percentile(r[k], 0.2) for r in runs.values()] + [g[q] - 3 * g[q + "_err"]]) - s
    hi = lambda q, k, s: max([np.percentile(r[k], 99.8) for r in runs.values()] + [g[q] + 3 * g[q + "_err"]]) + s
    xr, yr = (lo("Delta2_star", "D", 0.01), hi("Delta2_star", "D", 0.01)), (lo("n_star", "n", 0.005), hi("n_star", "n", 0.005))
    handles = []
    for i, (label, r) in enumerate(runs.items()):
        H, xe, ye = np.histogram2d(r["D"], r["n"], bins=70, range=[xr, yr])
        H = gaussian_filter(H, 1.2)
        col = f"C{i}"
        ax.contourf(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H.T, levels=contour_levels(H) + [H.max()],
                    colors=[col], alpha=0.25)
        ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), H.T, levels=contour_levels(H), colors=[col])
        handles.append(plt.Line2D([], [], color=col, label=f"{label}: Delta2* {np.median(r['D']):.3f} "
                                  f"± {r['D'].std():.3f}, n* {np.median(r['n']):.3f} ± {r['n'].std():.3f}"))
        msg = f"{label}: {len(r['D'])} samples, Delta2_star {np.median(r['D']):.3f} +- {r['D'].std():.3f}, " \
              f"n_star {np.median(r['n']):.3f} +- {r['n'].std():.3f}"
        if r["gamma_1"] is not None:
            low = r["gamma_1"] < 0.45
            msg += f"; gamma_1 cube < 0.45: {low.mean():.1%} (Delta2_star median {np.median(r['D'][low]) if low.any() else np.nan:.3f})"
        print(msg)
    sx, sy, rho = g["Delta2_star_err"], g["n_star_err"], g["r"]
    C = np.array([[sx**2, rho * sx * sy], [rho * sx * sy, sy**2]])
    w, v = np.linalg.eigh(C)
    th = np.linspace(0, 2 * np.pi, 200)
    for ns, ls in ((1, "-"), (2, "--")):
        # 2D 68/95% regions: Delta chi2 = 2.30, 6.18
        r2 = {1: 2.30, 2: 6.18}[ns]
        e = (v @ (np.sqrt(w * r2)[:, None] * np.array([np.cos(th), np.sin(th)])))
        ax.plot(g["Delta2_star"] + e[0], g["n_star"] + e[1], "k", ls=ls)
    handles.append(plt.Line2D([], [], color="k", label=f"DESI DR1 Gaussian (68, 95%)"))
    ax.set_xlim(xr), ax.set_ylim(yr)
    ax.set_xlabel(r"$\Delta^2_\star$"), ax.set_ylabel(r"$n_\star$")
    ax.legend(handles=handles, fontsize=7.5, loc="upper right")
    ax.set_title("DR1+hires chains (blinded) and DR1", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
