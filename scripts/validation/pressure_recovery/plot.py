"""Figures and tables of the recovery test from the files of analyze.py and prior_only.py.

    python scripts/validation/pressure_recovery/plot.py      (writes png and tables.json in $SCRATCH/pressure_recovery/analysis)
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from getdist import MCSamples
from scipy.stats import chi2 as chi2_dist

S = Path(os.environ["SCRATCH"])
A = S / "pressure_recovery" / "analysis"
CHAINS = S / "out_DESI_DR1" / "pressure_recovery"
EMU = {"A_ratio": ("A: kF + ln(kF_filt/kF)", "#0072B2"), "B_u0": ("B: kF + u0", "#D55E00"),
       "D_kfilt": ("D: kF + ln kF_filt", "#009E73")}
MOCKS = {"mpg_central": "mpg_central", "mpg_seed": "mpg_seed", "mpg_reio": "mpg_reio", "nyx_average": "nyx average",
         "cgan_average": "cgan average"}
SIGMA = np.array([0.0395, 0.0314])  # base3 DR1+hires forecast: one common unit for all the runs
STAR = (r"$\Delta^2_\star$", r"$n_\star$")
R = {(e, m): json.loads((A / f"{e}__{m}.json").read_text()) for e in EMU for m in [*MOCKS, "DR1hires"]}
N = {(e, m): np.load(A / f"{e}__{m}.npz") for e in EMU for m in [*MOCKS, "DR1hires"]}
PRIOR = {e: np.load(A / f"prior__{'A_ratio' if e == 'D_kfilt' else e}_mpg_central.npz") for e in EMU}  # A and D share it
plt.rcParams.update({"font.size": 13, "axes.grid": False, "legend.frameon": False})


def contour(ax, values, color, fill=False, label=None, style="-"):
    mc = MCSamples(samples=values, names=["x", "y"], settings={"smooth_scale_2D": 0.35, "fine_bins_2D": 256}, sampler="mcmc")
    d = mc.get2DDensityGridData("x", "y", num_plot_contours=2)
    levels = sorted(d.contours)
    if fill:
        ax.contourf(d.x, d.y, d.P, levels=[*levels, d.P.max() * 1.01], colors=[color, color], alpha=0.25)
    ax.contour(d.x, d.y, d.P, levels=levels, colors=color, linewidths=[1.2, 2.2], linestyles=style)
    ax.plot([], [], color=color, lw=2.2, ls=style, label=label)


def fit_file(e, m):
    return json.loads((A / f"bestfit__{'model_' + e if m == 'DR1hires' else e + '_' + m}.json").read_text())


def best_fit(e, m):
    return np.array(fit_file(e, m)["hull"]["star"])  # refine_best_fit.py


truth = {m: np.array(R["A_ratio", m]["mean"]) - R["A_ratio", m]["shift"] for m in MOCKS}

# n_s entered the Nyx ICs twice (scripts/validation/nyx_tilt): corrected truth of nyx_average; for cgan it is only a possibility
archive_nyx = truth["nyx_average"]
truth["nyx_average"] = np.array([0.3379, -2.3325])
for e in EMU:
    r = R[e, "nyx_average"]
    r["shift"] = np.array(r["mean"]) - truth["nyx_average"]
    r["distance2"] = float(r["shift"] @ np.linalg.solve(np.cov(np.asarray(N[e, "nyx_average"]["star"]).T), r["shift"]))
other_truth = {"nyx_average": archive_nyx, "cgan_average": np.array([0.3314, -2.3460])}

# 1. shifts
fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for k, ax in enumerate(axes):
    ax.axvspan(-1, 1, color="0.92")
    ax.axvline(0, color="k", lw=1)
    for i, m in enumerate(MOCKS):
        for j, (e, (label, color)) in enumerate(EMU.items()):
            y = -i - 0.22 * (j - 1)
            r = R[e, m]
            ax.errorbar(r["shift"][k] / SIGMA[k], y, xerr=r["std"][k] / SIGMA[k], fmt="o", color=color, capsize=3, ms=7,
                        label=label if i == 0 else None)
            ax.plot((best_fit(e, m)[k] - truth[m][k]) / SIGMA[k], y, "D", mfc="none", color=color, ms=7)
    ax.set_xlabel(STAR[k] + r": minus truth [forecast $\sigma$]")
axes[0].plot([], [], "D", mfc="none", color="0.3", label="best fit")
axes[0].set_yticks([-i for i in range(len(MOCKS))], list(MOCKS.values()))
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(A / "shifts.png", dpi=170)

# 2. contours per mock, with the prior + hull alone
fig, axes = plt.subplots(2, 3, figsize=(17, 11), sharex=True, sharey=True)
for ax, m in zip(axes.flat, MOCKS):
    for e, (label, color) in EMU.items():
        contour(ax, N[e, m]["star"] - truth[m], color, label=label)
    ax.axhline(0, color="k", lw=0.8, ls=":")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.set_title(MOCKS[m])
for e, (label, color) in EMU.items():
    contour(axes.flat[5], PRIOR[e]["star"] - truth["mpg_central"], color, label=label)
axes.flat[5].set_title("No data: priors and hull only\n(relative to the mpg_central truth)")
axes.flat[5].axhline(0, color="k", lw=0.8, ls=":")
axes.flat[5].axvline(0, color="k", lw=0.8, ls=":")
axes.flat[0].legend(loc="upper left")
axes.flat[0].set_xlim(-0.16, 0.2)
axes.flat[0].set_ylim(-0.085, 0.085)
for ax in axes[1]:
    ax.set_xlabel(r"$\Delta^2_\star$ - truth")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$n_\star$ - truth")
fig.tight_layout()
fig.savefig(A / "contours.png", dpi=170)

# 4. IGM histories, posterior minus truth
ROWS = {"mF": r"$\bar F$ / truth - 1", "T0": r"$T_0$ - truth [$10^4$ K]", "gamma": r"$\gamma$ - truth"}
fig, axes = plt.subplots(3, 5, figsize=(21, 11), sharex=True, sharey="row")
for col, m in enumerate(MOCKS):
    for row, (q, name) in enumerate(ROWS.items()):
        ax = axes[row, col]
        for j, (e, (label, color)) in enumerate(EMU.items()):
            d = N[e, m]
            t = d[q + "_true"]
            scale = t if q == "mF" else 1.0
            ax.errorbar(d["z"] + 0.03 * (j - 1), (d[q + "_mean"] - t) / scale, yerr=d[q + "_std"] / scale, fmt="o", ms=4,
                        color=color, label=label)
        ax.axhline(0, color="k", lw=0.8)
        if row == 0:
            ax.set_title(MOCKS[m])
        if row == 2:
            ax.set_xlabel("z")
        if col == 0:
            ax.set_ylabel(name)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
fig.tight_layout(rect=(0.01, 0, 1, 0.95))
fig.savefig(A / "igm.png", dpi=150)

# tables
T = {"shifts": [], "rms": {}, "prior": {}, "dr1": {}, "igm": []}
for m in MOCKS:
    for e in EMU:
        r = R[e, m]
        T["shifts"].append({"mock": m, "emu": e, "fc": (np.array(r["shift"]) / SIGMA).tolist(), "std": r["std"],
                            "own": (np.array(r["shift"]) / r["std"]).tolist(), "d2": r["distance2"],
                            "best": ((best_fit(e, m) - truth[m]) / SIGMA).tolist(), "steps": r["steps_over_tau"],
                            "outside": r["outside_training_points"]})
        T["igm"].append({"mock": m, "emu": e, **{q: float(np.sqrt(np.nanmean(np.square(np.array(r["igm"][q]["nsigma"], float)))))
                                                 for q in ROWS}})
for e in EMU:
    x = np.array([t["fc"] for t in T["shifts"] if t["emu"] == e])
    b = np.array([t["best"] for t in T["shifts"] if t["emu"] == e])
    T["rms"][e] = {"mean": np.sqrt((x**2).mean(0)).tolist(), "best": np.sqrt((b**2).mean(0)).tolist()}
    p = PRIOR[e]["star"]
    T["prior"][e] = {"mean": p.mean(0).tolist(), "std": p.std(0).tolist(), "tau": float(PRIOR[e]["tau"]),
                     "shift": ((p.mean(0) - truth["mpg_central"]) / SIGMA).tolist()}
    r = R[e, "DR1hires"]
    T["dr1"][e] = {"minus_A": ((np.array(r["mean"]) - np.array(R["A_ratio", "DR1hires"]["mean"])) / SIGMA).tolist(), "std": r["std"],
                   "outside": r["outside_training_points"], "steps": r["steps_over_tau"],
                   "hull": sorted(((k, v["any_z"]) for k, v in r["hull"].items()), key=lambda x: -x[1])[:5],
                   "edges": {k: max(v) for k, v in r["edges"].items() if max(v) > 0.04}}
DOF = 802 - 34 - 11  # data points - sampled parameters - marginalized resolution coefficients
T["fit"] = []
for m in [*MOCKS, "DR1hires"]:
    for e in EMU:
        f = fit_file(e, m)
        value = f["hull"]["chi2"]
        # a noiseless mock has no noise term: with noise, the expected chi2 is dof + value
        T["fit"].append({"data": m, "emu": e, "chi2": value, "dof": DOF, "prob": float(chi2_dist.sf(value, DOF)),
                         "prob_noise": float(chi2_dist.sf(DOF + value, DOF)), "gain": f["hull"]["value"] - f["wide"]["value"],
                         "min_slack": f["hull"]["min_slack"]})
T["tilted"] = [{"mock": m, "emu": e, "mean": ((np.array(R[e, m]["mean"]) - t) / SIGMA).tolist(),
                "best": ((best_fit(e, m) - t) / SIGMA).tolist()} for m, t in other_truth.items() for e in EMU]
STAR_BLIND = R["A_ratio", "DR1hires"]["blinding"]
T["dr1_values"] = {e: {"mean": (np.array(R[e, "DR1hires"]["mean"]) - [STAR_BLIND["Delta2_star"], STAR_BLIND["n_star"]]).tolist(),
                       "std": R[e, "DR1hires"]["std"], "best": best_fit(e, "DR1hires").tolist()} for e in EMU}
T["strip_prior"] = {k: v for k, v in json.loads((A / "strip.json").read_text()).items()}
(A / "tables.json").write_text(json.dumps(T, indent=1))
print(json.dumps({k: T[k] for k in T if k not in ("shifts", "strip_prior")}))
