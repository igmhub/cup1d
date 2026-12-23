"""Posteriors with their priors: Delta2_star - n_star with the hull drawn, and corner plots against the IGM groups and LLS.

    python scripts/validation/pressure_recovery/corners.py [stars|DATA ...]     (default: everything)

Prior samples: prior_only.py (prior box and training hull, no data). DR1+hires is NOT blinded here (offsets removed; user,
2026-12-23). Writes stars.png, corner__<data>__<group>.png and strip.json in $SCRATCH/pressure_recovery/analysis.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # never the shared GPU of a login node
import matplotlib

matplotlib.use("Agg")
import getdist
import matplotlib.pyplot as plt
import numpy as np
from getdist import MCSamples, plots

from cup1d.emulator.hull import TrainingDomain
from cup1d.postprocessing.labels import parameter_label

getdist.chains.print_load_details = False
S = Path(os.environ["SCRATCH"])
A, CHAINS = S / "pressure_recovery" / "analysis", S / "out_DESI_DR1" / "pressure_recovery"
EMU = {"A_ratio": ("A: kF + ln(kF_filt/kF)", "#0072B2"), "B_u0": ("B: kF + u0", "#D55E00"),
       "D_kfilt": ("D: kF + ln kF_filt", "#009E73")}
DATA = {"mpg_central": "mpg_central", "mpg_seed": "mpg_seed", "mpg_reio": "mpg_reio", "nyx_average": "nyx average",
        "cgan_average": "cgan average", "DR1hires": "DR1+HIRES (not blinded)"}
GROUPS = {"tau_eff": "mean flux", "sigT_kms": "thermal broadening", "gamma": "temperature-density slope",
          "kF_kms": "pressure smoothing kF", "kF_filt_kms": "filtering scale kF_filt", "u0_eV_per_mp": "heating u0"}
STAR, LLS = ("Delta2_star", "n_star"), "HCD_damp1_0"
ONLY = os.environ.get("GROUPS_ONLY", "")
GREY = "0.55"
OWN_IGM = ("mpg_central",)  # nodes of 1 are the truth only here: the chains of Nyx and cgan store them by mistake (problems.md)
# n_s entered the Nyx ICs twice (scripts/validation/nyx_tilt): confirmed for nyx_central, and nyx_seed has the same configuration
# (user, 2026-12-23), so this is the truth of nyx_average; not verified for cgan, where both are drawn
CORRECTED = {"nyx_average": (0.3379, -2.3325)}
TILTED = {"cgan_average": (0.3314, -2.3460)}
SUITE = {"A_ratio": "mpg_filt", "B_u0": "mpg_u0", "D_kfilt": "mpg_filt"}


def prior_of(emu, data):
    """One prior for the three MPG mocks (same cosmology and fiducial IGM), and for A and D (same parameters and hull)."""
    emu = "A_ratio" if emu == "D_kfilt" else emu
    name = f"model_{emu}" if data == "DR1hires" else f"{emu}_{'mpg_central' if data.startswith('mpg') else data}"
    return np.load(A / f"prior__{name}.npz")


def posterior(emu, data, n=40000):
    folder = CHAINS / emu / data / "chain_1"
    result = np.load(folder / "sampler_results.npy", allow_pickle=True).item()
    names = list(result["parameter_names"])
    chain, derived = np.load(folder / "chain.npy", mmap_mode="r"), np.load(folder / "derived.npz")
    pick = np.random.default_rng(3).choice(chain.shape[0] * chain.shape[1], n, replace=False)
    low, high = np.array([result["parameter_bounds"][p] for p in names]).T
    values = low + (high - low) * np.asarray(chain).reshape(-1, len(names))[pick]
    out = {p: values[:, i] for i, p in enumerate(names)}
    offsets = result["blinding"] or {}
    for p in STAR:
        out[p] = derived[p].reshape(-1)[pick] - offsets.get(p, 0.0)
    return out, result["parameter_bounds"], result["truth"] or {}


def allowed(prior):
    """Region of (Delta2_star, n_star) inside the Delta2_p - n_p hull at every redshift and inside the As, ns box."""
    free = list(prior["names"])
    i, j = free.index("As"), free.index("ns")
    ln_as = np.linspace(np.log(prior["low"][i]), np.log(prior["high"][i]), 500)
    ns = np.linspace(prior["low"][j], prior["high"][j], 500)
    grid = np.column_stack([np.ones(ln_as.size * ns.size), *(g.ravel() for g in np.meshgrid(ln_as, ns))])
    d2p, n_p = np.exp(grid @ prior["linear_Delta2_p"]), grid @ prior["linear_n_p"]
    ok = np.ones(len(grid), bool)
    suite = "mpg_u0" if "u0_eV_per_mp" in prior["params"] else "mpg_filt"
    domain = TrainingDomain(suite, prior["linear_z"], margin=0.05)
    hull = next(h for h in domain.hull.hulls if {domain.params[h.dim0], domain.params[h.dim1]} == {"Delta2_p", "n_p"})
    for k in range(d2p.shape[1]):
        pair = {"Delta2_p": d2p[:, k], "n_p": n_p[:, k]}
        points = np.column_stack([pair[domain.params[hull.dim0]], pair[domain.params[hull.dim1]]])
        ok &= np.all(points @ hull.eq.T + hull.eq2[:, 0] <= hull.tol, axis=1)
    shape = (ns.size, ln_as.size)
    return tuple(v.reshape(shape) for v in (np.exp(grid @ prior["linear_Delta2_star"]), grid @ prior["linear_n_star"], ok * 1.0))


def contour(ax, x, y, color, fill=False, label=None):
    mc = MCSamples(samples=np.column_stack([x, y]), names=["x", "y"], settings={"smooth_scale_2D": 0.35, "fine_bins_2D": 256},
                   sampler="mcmc")
    d = mc.get2DDensityGridData("x", "y", num_plot_contours=2)
    levels = sorted(d.contours)
    if fill:
        ax.contourf(d.x, d.y, d.P, levels=[levels[0], levels[1], d.P.max() * 1.01], colors=["0.86", "0.72"])
        ax.fill_between([], [], color="0.79", label=label)
    else:
        ax.contour(d.x, d.y, d.P, levels=levels, colors=color, linewidths=[1.2, 2.3])
        ax.plot([], [], color=color, lw=2.3, label=label)


def stars():
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), sharex=True, sharey=True)
    for ax, (data, title) in zip(axes.flat, DATA.items()):
        prior = prior_of("A_ratio", data)
        contour(ax, *prior["star"][::5].T, None, fill=True, label="priors and hull alone, 68% and 95%")
        x, y, ok = allowed(prior)
        ax.contour(x, y, ok, levels=[0.5], colors="k", linewidths=2)
        ax.plot([], [], "k", lw=2, label=r"hard limit from $\Delta^2_p$, $n_p$ (5% margin included)")
        for emu, (label, color) in EMU.items():
            post, _, truth = posterior(emu, data)
            contour(ax, post["Delta2_star"], post["n_star"], color, label=label)
        if truth:
            ax.plot(*CORRECTED.get(data, (truth["Delta2_star"], truth["n_star"])), "*", color="k", ms=17, mec="w", label="truth")
        if data in TILTED:
            ax.plot(*TILTED[data], "*", color="w", ms=17, mec="k", label="truth if n_s is applied twice in the ICs")
        ax.set_title(title)
    axes[0, 0].set_xlim(0.12, 0.66)
    axes[0, 0].set_ylim(-2.42, -2.17)
    for ax in axes[1]:
        ax.set_xlabel(r"$\Delta^2_\star$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$n_\star$")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(A / "stars.png", dpi=140)
    plt.close(fig)


def corner(data, group):
    emus = [e for e in EMU if (group != "kF_filt_kms" or e != "B_u0") and (group != "u0_eV_per_mp" or e == "B_u0")]
    params = [*STAR, *(f"{group}_{i}" for i in range(4)), LLS]
    found = {e: posterior(e, data) for e in emus}
    bounds = found[emus[0]][1]
    prior = prior_of(emus[0], data)
    free = list(prior["names"])
    grey = {p: prior["theta"][:, free.index(p)] for p in params if p in free}
    grey.update({p: prior["theta_star"][:, i] for i, p in enumerate(STAR)})
    grey[LLS] = np.random.default_rng(4).uniform(*bounds[LLS], len(grey[STAR[0]]))  # not in the hull: its flat prior
    labels = [parameter_label(p).strip("$") for p in params]
    ranges = {p: list(bounds[p]) for p in params if p not in STAR}
    make = lambda v: MCSamples(samples=np.column_stack([v[p] for p in params]), names=params, labels=labels, ranges=ranges,
                               settings={"smooth_scale_2D": 0.4, "smooth_scale_1D": 0.4}, sampler="uncorrelated")
    limits = {}
    for p in params:
        q = np.array([np.quantile(found[e][0][p], [0.001, 0.999]) for e in emus])
        lo, hi = q[:, 0].min(), q[:, 1].max()
        pad = 0.12 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        if p in ranges:
            width = ranges[p][1] - ranges[p][0]
            lo, hi = max(lo, ranges[p][0] - 0.03 * width), min(hi, ranges[p][1] + 0.03 * width)
        limits[p] = (lo, hi)
    g = plots.get_subplot_plotter(width_inch=14)
    g.settings.axes_fontsize, g.settings.lab_fontsize, g.settings.legend_fontsize = 12, 18, 17
    g.settings.alpha_filled_add = 0.75
    g.settings.linewidth, g.settings.linewidth_contour = 2, 1.8
    g.settings.figure_legend_loc = "center right"
    truth = {**found[emus[0]][2], **dict(zip(STAR, CORRECTED.get(data, ())))}
    own_igm = data in OWN_IGM  # nodes of 1 (0 for tau) are the truth only if the fiducial history is that of the simulation
    marks = {p: truth[p] for p in params if p in truth and np.isfinite(truth[p]) and (p in (*STAR, LLS) or own_igm)}
    g.triangle_plot([make(grey), *(make(found[e][0]) for e in emus)], params, filled=[True] + [False] * len(emus),
                    contour_colors=[GREY, *(EMU[e][1] for e in emus)], contour_lws=[1] + [1.8] * len(emus),
                    legend_labels=["priors and hull alone", *(EMU[e][0] for e in emus)], param_limits=limits,
                    markers=marks, marker_args={"color": "k", "ls": "--", "lw": 1})
    for i in range(len(params)):  # prior limits
        for j in range(i + 1):
            ax = g.subplots[i, j]
            for edge in ranges.get(params[j], ()):
                if limits[params[j]][0] <= edge <= limits[params[j]][1]:
                    ax.axvline(edge, color="#CC0000", lw=1.6)
            if j < i:
                for edge in ranges.get(params[i], ()):
                    if limits[params[i]][0] <= edge <= limits[params[i]][1]:
                        ax.axhline(edge, color="#CC0000", lw=1.6)
    g.fig.suptitle(f"{DATA[data]}: {GROUPS[group]}", x=0.98, y=0.99, ha="right", fontsize=18)
    g.export(str(A / f"corner__{data}__{group}.png"), dpi=100)
    plt.close("all")


def strip():
    """Fraction of samples in the 5% strip between the training points and the wall, split by pairs with and without cosmology,
    for the prior alone; the chains are in the files of analyze.py."""
    out = {}
    for emu in ("A_ratio", "B_u0"):
        for data in ("mpg_central", "nyx_average", "cgan_average", "DR1hires"):
            prior = prior_of(emu, data)
            domain = TrainingDomain(SUITE[emu], prior["linear_z"], margin=0.0)
            points, outside = prior["inputs"], {}
            for h in domain.hull.hulls:
                p = points[..., [h.dim0, h.dim1]].reshape(-1, 2)
                bad = np.concatenate([np.any(q @ h.eq.T + h.eq2[:, 0] > h.tol, axis=1) for q in np.array_split(p, 40)])
                outside[f"{domain.params[h.dim0]}|{domain.params[h.dim1]}"] = bad.reshape(len(points), -1).any(1)
            out[f"{emu}/{data}"] = {"any": float(np.any(list(outside.values()), axis=0).mean()),
                                    "pairs": {k: float(v.mean()) for k, v in outside.items()}}
    (A / "strip.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v["any"] for k, v in out.items()}))



if __name__ == "__main__":
    todo = sys.argv[1:] or ["stars", "strip", *DATA]
    for item in todo:
        if item in DATA:
            for group in (GROUPS if not ONLY else ONLY.split(",")):
                corner(item, group)
        else:
            {"stars": stars, "strip": strip}[item]()
        print("done", item, flush=True)
