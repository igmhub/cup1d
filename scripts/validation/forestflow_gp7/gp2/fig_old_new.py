"""Old (forest_mpg_gp) vs new emulator (7 inputs, z_r=15): P1D and P3D (two mu wedges) per redshift.
Solid: leave-one-simulation-out median, band sigma68; dashed: mpg_seed; dotted: mpg_reio. Ratios to the baseline fit."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from forestflow.plots.style import apply_house_style
from forestflow.utils import sigma68
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; OUT = "/global/homes/j/jjchaves/claude_figures"
EM = {"cur_fixp3d": ("current forest_mpg_gp", "C0"), "loop_2.5_kfc_15": ("new: 7 inputs (+ $k_{F,\\rm filt}$, $z_r=15$)", "C1")}
R = {c: dict(np.load(f"{G2}/res_{c}.npz", allow_pickle=True)) for c in EM}
F = dict(np.load("/pscratch/sd/j/jjchaves/ff_small_scales/fits/k3d4.5_k1d6.0_mpg_reio/joint_compare_5543333_1.npz", allow_pickle=True))
nk, nmu = [int(v) for v in F["p3d_shape"]]; d0 = R["cur_fixp3d"]
k3 = np.nanmean(d0["k3"].reshape(nk, nmu), 1)
def wedge(a, lo, hi):   # (..., n_cells) -> (..., nk) mean over mu bins in [lo, hi)
    m = np.arange(nmu); sel = (m >= lo * nmu) & (m < hi * nmu)
    return np.nanmean(a.reshape(*a.shape[:-1], nk, nmu)[..., sel], -1)
def figure(get, x, xlab, ylab, title, fn, xmax, ylim):
    apply_house_style(); zs = sorted(set(d0["l1o_z"]))
    fig, axs = plt.subplots(6, 2, figsize=(15, 15), sharex=True, sharey=True, gridspec_kw={"hspace": 0.06, "wspace": 0.04, "top": 0.95}); axs = axs.T.reshape(-1)
    for i, zz in enumerate(zs):
        ax = axs[i]
        for c, (name, col) in EM.items():
            l1o, seed, reio = get(R[c]); r = l1o[R[c]["l1o_z"] == zz]; med, s = np.nanmedian(r, 0), sigma68(r)
            ax.plot(x, med, color=col, lw=1.8, label=name); ax.fill_between(x, med - s, med + s, color=col, alpha=0.12)
            ax.plot(x, seed[np.isclose(R[c]["seed_z"], zz)][0], color=col, lw=1.1, ls="--")
            ax.plot(x, reio[np.isclose(R[c]["reio_z"], zz)][0], color=col, lw=1.1, ls=":")
        ax.set_xscale("log"); ax.set_ylim(*ylim); ax.set_xlim(right=xmax)
        for yv, ls in ((0.01, "--"), (-0.01, "--"), (0, ":")): ax.axhline(yv, ls=ls, color="k", lw=0.7)
        ax.text(0.03, 0.85, f"$z={zz:.2f}$", transform=ax.transAxes, fontsize=14)
    leg = axs[-1]; leg.axis("off"); h, l = axs[0].get_legend_handles_labels()
    leg.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.8), fontsize=13, title="solid: leave-one-out median, band $\\sigma_{68}$\ndashed: mpg_seed   dotted: mpg_reio", title_fontsize=12)
    for j in (5, 10): axs[j].set_xlabel(xlab, fontsize=15); axs[j].tick_params(labelbottom=True)
    fig.text(0.07, 0.5, ylab, va="center", rotation="vertical", fontsize=16); fig.suptitle(title, fontsize=14)
    fig.savefig(f"{OUT}/{fn}", dpi=80, bbox_inches="tight"); print(f"{OUT}/{fn}")
k1 = d0["k"]
figure(lambda d: (d["l1o"], d["seed"], d["reio"]), k1, r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", "P1D emulator / baseline fit $-1$",
       "P1D: current vs new emulator (leave-one-simulation-out, mpg_seed, mpg_reio)", "old_new_p1d.png", 6.0, (-0.05, 0.05))
for lo, hi, tag in ((0, 0.5, "mu0-0.5"), (0.5, 1.0, "mu0.5-1")):
    figure(lambda d: (wedge(d["l1o_p3d"], lo, hi), wedge(d["seed_p3d"], lo, hi), wedge(d["reio_p3d"], lo, hi)), k3, r"$k\, [\mathrm{Mpc}^{-1}]$",
           "P3D emulator / baseline fit $-1$", f"P3D, $\\mu$ in [{lo}, {hi}): current vs new emulator", f"old_new_p3d_{tag}.png", 4.6, (-0.05, 0.05))
# numbers
rms = lambda a: 100 * np.sqrt(np.nanmean(a ** 2))
for c, (name, _) in EM.items():
    d = R[c]; S = d["l1o_sims"]; g = sorted(set(S)); k = d["k"]
    out = [name]
    for lab, sel in (("P1D k1-3", (k >= 1) & (k < 3)), ("P1D k3-5.5", (k >= 3) & (k < 5.5))):
        per = [rms(d["l1o"][S == s][:, sel]) for s in g]; out.append(f"{lab} {np.median(per):.2f}/{np.percentile(per, 84):.2f}/{max(per):.1f} seed {rms(d['seed'][:, sel]):.2f} reio {rms(d['reio'][:, sel]):.2f}")
    for lab, (lo, hi) in (("P3D mu<0.5", (0, 0.5)), ("P3D mu>0.5", (0.5, 1))):
        per = [rms(wedge(d["l1o_p3d"][S == s], lo, hi)) for s in g]
        out.append(f"{lab} {np.median(per):.2f}/{np.percentile(per, 84):.2f}/{max(per):.1f} seed {rms(wedge(d['seed_p3d'], lo, hi)):.2f} reio {rms(wedge(d['reio_p3d'], lo, hi)):.2f}")
    print(" | ".join(out))
