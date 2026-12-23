"""UNBLINDED Delta2_star - n_star: DR1+hires chains, best fits (stars), literature, DESI DR1 and Planck 2018 (2026-12-20).

    python star_minima_literature.py <out.png> [--chains label=folder ...] [--minimum label=fit.json ...]

Layout of PosteriorPlotter.star_literature (cup1d.postprocessing.posterior.star.plot_star_literature) for the
forest_mpg7a DR1+hires chain, plus the forest_mpg_gp chain (contours), Planck 2018 (base_mnu plikHM TTTEEE lowl lowE,
Gaussian of its chain, 68/95%) and best fits as stars. Fits are global_min.py json files (blinded star values); the
DR1 blinding offsets (data/blinding_dr1.npy) are subtracted from chains and best fits.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import chi2 as chi2d, norm  # noqa: E402

from cup1d.postprocessing.literature import load_blinding_dr1  # noqa: E402
from cup1d.postprocessing.posterior.samples import PosteriorSamples  # noqa: E402
from cup1d.postprocessing.posterior.star import _contourf, marginal_density, plot_star_literature  # noqa: E402

B = "/pscratch/sd/j/jjchaves/out_DESI_DR1/DESIY1_QMLE3__Karacayli2022/global_opt/"
CHAINS = {"forest_mpg7a (DR1+hires)": B + "forest_mpg7a/chain_2", "forest_mpg_gp (DR1+hires)": B + "forest_mpg_gp/chain_4"}
PLANCK = ("/global/cfs/cdirs/desi/users/jjchaves/planck_linP_chains/COM_CosmoParams_fullGrid_R3.01/base_mnu/"
          "plikHM_TTTEEE_lowl_lowE_linP/base_mnu_plikHM_TTTEEE_lowl_lowE_zlinP")
MARKERS = ["*", "P", "X", "D", "^", "v"]
STAR_COLORS = ["gold", "deeppink", "cyan", "white", "lime"]
PLANCK_COLOR = "darkcyan"

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--minimum", nargs="+", default=[], help="label=global_min json")
ap.add_argument("--chains", nargs="+", default=None,
                help="label=chain folder; the first is drawn as the main chain (blue), the others in grey shades")
a = ap.parse_args()
if a.chains:
    CHAINS = dict(item.split("=", 1) for item in a.chains)
off = load_blinding_dr1()
offs = {k: off[k] for k in ("Delta2_star", "n_star")}
S = {lab: PosteriorSamples.from_cup1d_folder(f, blinding=offs, label=lab) for lab, f in CHAINS.items()}
main, others = list(S.values())[0], list(S.items())[1:]

names = [l.split()[0].rstrip("*") for l in open(PLANCK + ".paramnames")]
pc = np.loadtxt(PLANCK + ".txt")
pw, pd, pn = pc[:, 0], pc[:, 2 + names.index("linP_DL2_star")], pc[:, 2 + names.index("linP_n_star")]
mp = np.array([np.average(pd, weights=pw), np.average(pn, weights=pw)])
Cp = np.cov(np.vstack([pd, pn]), aweights=pw)

mins = []
for item in a.minimum:
    lab, f = item.split("=", 1)
    r = json.load(open(f))
    d, n = r["star"]["best"]["Delta2_star"] - offs["Delta2_star"], r["star"]["best"]["n_star"] - offs["n_star"]
    mins.append((lab, d, n, r["chi2"]))

ys = [m[2] for m in mins] + [mp[1]]
xs = [m[1] for m in mins] + [mp[0]]
for chain in S.values():  # the axes hold the 99% range of every chain
    xs += list(np.percentile(chain.column("Delta2_star"), [0.5, 99.5]))
    ys += list(np.percentile(chain.column("n_star"), [0.5, 99.5]))
fig = plot_star_literature(main, color="C0", xlim=(min(0.23, min(xs) - 0.02), max(0.52, max(xs) + 0.02)),
                           ylim=(min(-2.39, min(ys) - 0.01), max(-2.24, max(ys) + 0.01)))
amp, leg_ax, joint, slope = fig.axes[:4]
xlim, ylim = joint.get_xlim(), joint.get_ylim()
handles = list(leg_ax.get_legend().legend_handles)

for k, (olab, other) in enumerate(others):
    gcol, gmap = [("0.35", "Greys"), ("C1", "Oranges"), ("C2", "Greens")][k % 3]
    x, y, w = other.column("Delta2_star"), other.column("n_star"), other.weights
    _contourf(joint, x, y, w, color=gcol, cmap=gmap, ranges=[xlim, ylim], bins=60)
    for ax, v, lim in ((amp, x, xlim), (slope, y, ylim)):
        c, dens = marginal_density(v, w, value_range=lim, bins=120)
        ax.plot(c, dens, color=gcol, lw=2.5)
    handles.insert(1 + k, mlines.Line2D([], [], color=gcol, lw=3, label=olab))

t = np.linspace(0, 2 * np.pi, 300)
L = np.linalg.cholesky(Cp)
for p, lw in ((0.68, 2.5), (0.95, 1.5)):
    e = mp[:, None] + np.sqrt(chi2d.ppf(p, 2)) * L @ np.vstack([np.cos(t), np.sin(t)])
    joint.plot(*e, color=PLANCK_COLOR, lw=lw)
for ax, i, lim in ((amp, 0, xlim), (slope, 1, ylim)):
    g = np.linspace(*lim, 400)
    p = norm.pdf(g, mp[i], np.sqrt(Cp[i, i]))
    ax.plot(g, p / p.max(), color=PLANCK_COLOR, lw=2)
handles.append(mlines.Line2D([], [], color=PLANCK_COLOR, lw=2, label=r"$\mathit{Planck}$ 2018 (TTTEEE+lowE, $\Lambda$CDM+$m_\nu$)"))

for i, (lab, d, n, c2) in enumerate(mins):
    col = STAR_COLORS[i % len(STAR_COLORS)]
    joint.plot(d, n, MARKERS[i % len(MARKERS)], color=col, ms=18 if i == 0 else 13, mec="k", mew=1.2, zorder=10)
    amp.axvline(d, color="k", ls=":", lw=1.5)
    amp.plot(d, 1.05, MARKERS[i % len(MARKERS)], color=col, mec="k", ms=11, clip_on=False)
    slope.axvline(n, color="k", ls=":", lw=1.5)
    slope.plot(n, 1.05, MARKERS[i % len(MARKERS)], color=col, mec="k", ms=11, clip_on=False)
    handles.append(mlines.Line2D([], [], marker=MARKERS[i % len(MARKERS)], color=col, mec="k", ls="", ms=12,
                                 label=f"{lab}: $\\chi^2$ {c2:.2f}"))
    print(f"{lab}: chi2 {c2:.2f}, Delta2_star {d:.4f}, n_star {n:.4f} (unblinded)")
print(f"Planck 2018: Delta2_star {mp[0]:.4f} +- {np.sqrt(Cp[0, 0]):.4f}, n_star {mp[1]:.4f} +- {np.sqrt(Cp[1, 1]):.4f}")
for lab, s in S.items():
    print(f"{lab}: Delta2_star {np.average(s.column('Delta2_star'), weights=s.weights):.4f}, "
          f"n_star {np.average(s.column('n_star'), weights=s.weights):.4f} (unblinded mean)")
leg_ax.get_legend().remove()
leg_ax.legend(handles=handles, loc="center", fontsize=10, frameon=False, title="UNBLINDED")
joint.set_xlim(xlim)
joint.set_ylim(ylim)
fig.savefig(a.out, dpi=150, bbox_inches="tight")
print("wrote", a.out)
