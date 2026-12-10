"""Mock recovery against the position of each simulation in parameter space.

For the MPG hypercube (mpg_0-29, in the training set of forest_mpg_gp) and the Nyx grid (nyx_0-13,
cosmo_grid boxes sharing the seed of nyx_central), each simulation is placed at its true
(Delta2_star, n_star) and at its true IGM (mF, sigT_Mpc, gamma, kF_Mpc at a few z), with one encoding
in every figure: colour = Delta2_star shift at the baseline minimum and marker shape = n_star shift,
both in units of the production forecast sigma, binned at 0.5, 1 and 2 sigma (shape: circle < 0.5,
triangle up/down 0.5-1, triangle right/left 1-2, plus/cross > 2; orientation or fill gives the sign).
Each point carries its simulation number (c: central). Grey: the flat As-ns prior of the fits mapped
to the star plane, and the MPG training points with their pairwise convex hulls for the IGM (the
minimizer's hull check pools all redshifts).

Inputs: minimizer logs of mock_table.sh ($SCRATCH/mock_table/<sim>_none_base.log, MPG) and of
pipeline_box.sh ($SCRATCH/mocks_v2/logs/<sim>_5.log, Nyx). Run with env lace:
    python plot_shift_vs_params.py [--out DIR]
"""

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.spatial import ConvexHull

from cup1d.emulator.utils_sims import get_training_hc
from cup1d.utils.utils import get_path_repo
from lace.configuration import get_nyx_path

SIG_D, SIG_N = 0.0428, 0.0390  # production forecast widths, DR1 + hires (reference chain)
S = os.environ["SCRATCH"]
ZS = (2.4, 3.2, 4.2)
PAIRS = (("mF", "sigT_Mpc"), ("gamma", "sigT_Mpc"), ("kF_Mpc", "mF"))
LAB = {"mF": r"$\bar F$", "sigT_Mpc": r"$\sigma_T$ [Mpc]", "gamma": r"$\gamma$", "kF_Mpc": r"$k_F$ [1/Mpc]"}
# Nyx boxes whose IGM-truth fit is poor (chi2 > 130 for ~780 points) or with missing snapshots
FLAG = {"nyx_7", "nyx_9", "nyx_13"}
EDGES = [-1e9, -2, -1, -0.5, 0.5, 1, 2, 1e9]
CMAP = ListedColormap(["#08306b", "#3f7fbf", "#9ecae1", "#d9d9d9", "#fcae91", "#e3593d", "#99000d"])
NORM = BoundaryNorm(EDGES, CMAP.N)


def read_log(path):
    """(truth D2*, truth n*, shift D2*/sigma, shift n*/sigma) from a minimizer log, or None."""
    if not os.path.exists(path):
        return None
    t = open(path).read()
    d = re.search(r"Delta2_star\s+truth ([\d.]+)\s+min ([\d.]+)", t)
    n = re.search(r"n_star\s+truth (-?[\d.]+)\s+min (-?[\d.]+)", t)
    if not (d and n):
        return None
    td, md, tn, mn = map(float, (d.group(1), d.group(2), n.group(1), n.group(2)))
    return td, tn, (md - td) / SIG_D, (mn - tn) / SIG_N


def shape(s):
    """Marker for an n_star shift s (sigma) and whether it is filled."""
    a = abs(s)
    if a < 0.5:
        return "o", s >= 0
    if a < 1:
        return ("^" if s > 0 else "v"), True
    if a < 2:
        return (">" if s > 0 else "<"), True
    return ("P" if s > 0 else "X"), True


def actual_prior():
    """Flat As-ns prior of the mock fits (parameter_bounds of a baseline run) mapped to (Delta2_star, n_star)."""
    from cup1d.postprocessing.posterior.star import _fiducial_star_mapping

    f = sorted(glob.glob(f"{S}/mocks_v2/baseline/nyx_0/*/global_opt/forest_mpg_gp/chain_*/minimizer_results.npy"))[-1]
    r = np.load(f, allow_pickle=True).item()
    cfg = r["config"]
    As_fid, ns_fid, D2_fid, n_fid, lnk = _fiducial_star_mapping(str(cfg["fid_cosmo_label"]), float(cfg["z_star"]),
                                                                 float(cfg["kp_kms"]))
    (a0, a1), (n0, n1) = r["parameter_bounds"]["As"], r["parameter_bounds"]["ns"]
    t = np.linspace(0, 1, 200)
    As = np.r_[a0 + (a1 - a0) * t, np.full(200, a1), a1 - (a1 - a0) * t, np.full(200, a0)]
    ns = np.r_[np.full(200, n0), n0 + (n1 - n0) * t, np.full(200, n1), n1 - (n1 - n0) * t]
    return np.column_stack([D2_fid * As / As_fid * np.exp((ns - ns_fid) * lnk), n_fid + ns - ns_fid])


def results():
    """Recovery per suite: {suite: {sim: (tD, tn, sD, sn)}}, shifts nan while pending."""
    from cup1d.theory.cosmology import set_cosmo

    mpg = {f"mpg_{i}": read_log(f"{S}/mock_table/mpg_{i}_none_base.log") for i in range(30)}
    mpg["mpg_central"] = read_log(f"{S}/mock_table/mpg_central_none_base.log")
    star = {k: v["star_params"] for k, v in set_cosmo("mpg_0", return_all=True).items()}
    for s, v in mpg.items():
        if v is None:
            mpg[s] = (star[s]["Delta2_star"], star[s]["n_star"], np.nan, np.nan)
    nyx = {f"nyx_{i}": read_log(f"{S}/mocks_v2/logs/nyx_{i}_5.log") for i in range(14)}
    # nyx_central baseline (DR1+hires, IC correction; run before this batch, see README)
    nyx["nyx_central"] = (0.36019, -2.29851, (0.27386 - 0.36019) / SIG_D, (-2.27992 + 2.29851) / SIG_N)
    return {"mpg": mpg, "nyx": nyx}


def true_igm():
    """Native IGM history of each simulation: {sim: {par: array, 'z': array}}."""
    m = np.load(os.path.join(get_path_repo("lace"), "data", "sim_suites", "Australia20", "IGM_histories.npy"),
                allow_pickle=True).item()
    n = np.load(os.path.join(get_nyx_path(), "IGM_histories.npy"), allow_pickle=True).item()
    out = {f"mpg_{i}": m[f"mpg_{i}_0"] for i in range(30)}
    out["mpg_central"] = m["mpg_central"]
    out.update({f"nyx_{i}": n[f"nyx_{i}_0"] for i in range(14)})
    out["nyx_central"] = n["nyx_central"]
    return out


def at_z(hist, par, z):
    """Linear interpolation in z (nyx_13 lacks z = 3.2, 4.2); nan outside the history."""
    zz, v = np.asarray(hist["z"], float), np.asarray(hist[par], float)
    o = np.argsort(zz)
    return float(np.interp(z, zz[o], v[o], left=np.nan, right=np.nan))


def draw(ax, sims, x, y, res, size=95, fs=8):
    """Colour = Delta2_star shift bin, shape = n_star shift bin; number next to each point."""
    for s, xi, yi, v in zip(sims, x, y, res):
        if not (np.isfinite(xi) and np.isfinite(yi)):
            continue
        lab = "c" if s.endswith("central") else s.split("_")[1]
        if not np.isfinite(v[2]):
            ax.scatter(xi, yi, s=size / 5, color="0.7", zorder=1)
            ax.annotate(lab, (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=fs - 1, color="0.6")
            continue
        m, filled = shape(v[3])
        c = CMAP(NORM(v[2]))
        kw = dict(color=c, edgecolors="k", linewidths=0.6) if filled else dict(facecolors="none", edgecolors=c, linewidths=2)
        ax.scatter(xi, yi, marker=m, s=size, zorder=3, **kw)
        ax.annotate(lab, (xi, yi), xytext=(5, 4), textcoords="offset points", fontsize=fs,
                    color="C3" if s in FLAG else "k")


def legend(fig, y=-0.03):
    sh = [plt.Line2D([], [], ls="", marker=shape(v)[0], markersize=9, color="0.35",
                     markerfacecolor="0.35" if shape(v)[1] else "none", label=l)
          for v, l in ((0.2, r"$<0.5\sigma$, +"), (-0.2, r"$<0.5\sigma$, $-$"), (0.7, r"0.5–1$\sigma$, +"),
                       (-0.7, r"0.5–1$\sigma$, $-$"), (1.5, r"1–2$\sigma$, +"), (-1.5, r"1–2$\sigma$, $-$"),
                       (2.5, r"$>2\sigma$, +"), (-2.5, r"$>2\sigma$, $-$"))]
    sh.append(plt.Line2D([], [], ls="", marker="o", markersize=4, color="0.7", label="pending"))
    fig.legend(handles=sh, title=r"shape: $n_\star$ shift", loc="upper center", ncol=5, fontsize=9,
               bbox_to_anchor=(0.45, y))
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=NORM)
    return sm


def colorbar(fig, axs, sm):
    cb = fig.colorbar(sm, ax=axs, shrink=0.75, pad=0.015, ticks=[-2, -1, -0.5, 0.5, 1, 2], extend="both")
    cb.set_label(r"colour: $\Delta^2_\star$ shift [$\sigma$]")


def hull_outline(ax, pts, **kw):
    pts = pts[np.all(np.isfinite(pts), 1)]
    h = ConvexHull(pts)
    v = np.r_[h.vertices, h.vertices[0]]
    ax.plot(pts[v, 0], pts[v, 1], **kw)


def main(out):
    res = results()
    igm = true_igm()
    names, train = get_training_hc("mpg")[:2]
    train = np.asarray(train, dtype=float)
    col = {p: names.index(p) for p in names}

    # --- cosmology: MPG and Nyx side by side, same limits ---
    prior = actual_prior()
    allx = np.r_[[v[0] for r in res.values() for v in r.values()]]
    ally = np.r_[[v[1] for r in res.values() for v in r.values()]]
    xl = (allx.min() - 0.03, allx.max() + 0.03)
    yl = (ally.min() - 0.02, ally.max() + 0.02)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    for ax, suite in zip(axs, ("mpg", "nyx")):
        ax.plot(prior[:, 0], prior[:, 1], color="0.55", lw=1.2, ls="--", zorder=0, label="flat As–ns prior of the fits")
        sims = list(res[suite])
        r = [res[suite][s] for s in sims]
        draw(ax, sims, [v[0] for v in r], [v[1] for v in r], r)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel(r"$\Delta^2_\star$ (truth)")
        ax.set_title({"mpg": "MPG hypercube (training set)", "nyx": "Nyx grid (seed of nyx_central, IC corr.)"}[suite])
    axs[0].set_ylabel(r"$n_\star$ (truth)")
    axs[0].legend(loc="lower left", fontsize=8)
    colorbar(fig, axs, legend(fig))
    fig.text(0.45, -0.17, "c = central simulation; red numbers: Nyx boxes with a poor IGM-truth fit. "
             "The minimizer also rejects points outside the training hull (not drawn).", ha="center", fontsize=8)
    fig.savefig(f"{out}/shift_vs_cosmo.png", dpi=120, bbox_inches="tight")
    fig.savefig(f"{out}/shift_vs_cosmo.pdf", bbox_inches="tight")

    # --- IGM: same encoding; per panel, same limits for MPG and Nyx ---
    lims = {}
    for z in ZS:
        for px, py in PAIRS:
            tp = train[:, [col[px], col[py]]]
            vals = np.array([[at_z(igm[s], px, z), at_z(igm[s], py, z)] for suite in res for s in res[suite]])
            pts = vals[np.all(np.isfinite(vals), 1)]  # zoom on the simulations (hull drawn where it crosses)
            lo, hi = pts.min(0), pts.max(0)
            pad = 0.08 * (hi - lo)
            lims[(z, px, py)] = (lo - pad, hi + pad)
    for suite in ("mpg", "nyx"):
        sims = list(res[suite])
        r = [res[suite][s] for s in sims]
        fig, axs = plt.subplots(len(ZS), len(PAIRS), figsize=(17, 5.2 * len(ZS)))
        for i, z in enumerate(ZS):
            for j, (px, py) in enumerate(PAIRS):
                ax = axs[i, j]
                tp = train[:, [col[px], col[py]]]
                ax.scatter(tp[:, 0], tp[:, 1], s=3, color="0.88", zorder=0)
                hull_outline(ax, tp, color="0.5", lw=1)
                x = [at_z(igm[s], px, z) for s in sims]
                y = [at_z(igm[s], py, z) for s in sims]
                draw(ax, sims, x, y, r, size=70, fs=8)
                (x0, y0), (x1, y1) = lims[(z, px, py)]
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
                ax.set_xlabel(LAB[px])
                ax.set_ylabel(LAB[py])
                if j == 0:
                    ax.text(0.03, 0.92, f"z = {z}", transform=ax.transAxes, fontsize=11, weight="bold")
        fig.suptitle({"mpg": "MPG hypercube: true IGM", "nyx": "Nyx grid: true IGM"}[suite]
                     + " (zoom on the simulations, same limits for MPG and Nyx; grey: MPG training points, all z, and the hull the minimizer checks)", y=0.995)
        colorbar(fig, axs, legend(fig, y=0.0))
        fig.savefig(f"{out}/shift_vs_igm_{suite}.png", dpi=110, bbox_inches="tight")
        fig.savefig(f"{out}/shift_vs_igm_{suite}.pdf", bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    main(a.out)
