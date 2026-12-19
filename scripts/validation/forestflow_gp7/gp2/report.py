"""Combine res_<config>.npz of the GP option study: table + two-column per-redshift figure (L1O median and sigma68,
mpg_seed dashed, mpg_reio dotted)."""
import glob, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from forestflow.plots.style import apply_house_style
from forestflow.utils import sigma68
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"
R = {os.path.basename(f)[4:-4]: dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob(f"{G2}/res_*.npz"))}
k = next(iter(R.values()))["k"]; KS = {"k1-3": (k >= 1) & (k < 3), "k3-5.5": (k >= 3) & (k < 5.5)}
rms = lambda r, s: 100 * np.sqrt(np.mean(r[..., s] ** 2))
def summary(d):
    S, out = d["l1o_sims"], {}
    for kn, s in KS.items():
        per = np.array([rms(d["l1o"][S == g], s) for g in sorted(set(S))])
        out[kn] = (np.median(per), np.percentile(per, 84), per.max())
        out["seed " + kn], out["reio " + kn], out["inset " + kn] = rms(d["seed"], s), rms(d["reio"], s), rms(d["inset"], s)
    zs = sorted(set(d["l1o_z"]))
    out["z"] = [np.median([rms(d["l1o"][(S == g) & (d["l1o_z"] == zz)], KS["k3-5.5"]) for g in sorted(set(S))]) for zz in zs]
    return out
T = {c: summary(d) for c, d in R.items()}
order = sorted(T, key=lambda c: T[c]["k3-5.5"][0])
print("rms vs baseline fit [%]. L1O = per-sim median/p84/max (all rescalings in training, held-out sim at original mF)")
print(f"{'config':14s} {'L1O k1-3':>17s} {'L1O k3-5.5':>17s} | {'in-set':>11s} | {'seed':>11s} | {'reio':>11s} | worst-z L1O k3-5.5   loss")
for c in order:
    t = T[c]; f = lambda v: f"{v[0]:4.2f}/{v[1]:4.2f}/{v[2]:4.1f}"
    h = R[c]["hyper"].item(); extra = f"  alpha/c={h['alpha']/h['c']:.1e} ell=" + ",".join(f"{v:.2g}" for v in h["ell"]) if "ell" in h else ""
    print(f"{c:14s} {f(t['k1-3']):>17s} {f(t['k3-5.5']):>17s} | {t['inset k1-3']:4.2f}/{t['inset k3-5.5']:4.2f} | {t['seed k1-3']:4.2f}/{t['seed k3-5.5']:4.2f} | "
          f"{t['reio k1-3']:4.2f}/{t['reio k3-5.5']:4.2f} | {max(t['z']):4.2f} (z={sorted(set(R[c]['l1o_z']))[int(np.argmax(t['z']))]:.2f})  {float(R[c]['loss']):.4g}{extra}")
# figure: references + best of each family
fam = lambda p: [c for c in order if c.startswith(p)][:1]
import sys
show = sys.argv[1].split(",") if len(sys.argv) > 1 else [c for c in ("cur_fixp3d", "A") if c in T] + fam("ml_") + fam("looc_") + fam("loop_") + [c for c in ("Ap",) if c in T]
NAMES = {"loop_2.5_kfilt_add": "same + filtering scale from T0(z) (7 inputs)", "cur_fixp3d": "current forest_mpg_gp", "loop_2.5": "shared Matern-5/2, P1D-LOO hyperparameters",
         "Ap": "per-coefficient Matern-3/2 + linear mean, P1D-LOO", "A": "per-coefficient, coefficient-LOO (A)"}
apply_house_style(); zs = sorted(set(R[show[0]]["l1o_z"]))
fig, axs = plt.subplots(6, 2, figsize=(15, 15), sharex=True, sharey=True, gridspec_kw={"hspace": 0.06, "wspace": 0.04, "top": 0.95})
axs = axs.T.reshape(-1)
for i, zz in enumerate(zs):
    ax = axs[i]
    for j, c in enumerate(show):
        d = R[c]; col = f"C{j}"; r = d["l1o"][d["l1o_z"] == zz]; med, s = np.median(r, 0), sigma68(r)
        ax.plot(k, med, color=col, lw=1.8, label=NAMES.get(c, c)); ax.fill_between(k, med - s, med + s, color=col, alpha=0.08)
        ax.plot(k, med + s, color=col, lw=0.6, alpha=0.6); ax.plot(k, med - s, color=col, lw=0.6, alpha=0.6)
        ax.plot(k, d["seed"][np.isclose(d["seed_z"], zz)][0], color=col, lw=1.0, ls="--")
        ax.plot(k, d["reio"][np.isclose(d["reio_z"], zz)][0], color=col, lw=1.0, ls=":")
    ax.set_xscale("log"); ax.set_ylim(-0.05, 0.05)
    for yv, ls in ((0.01, "--"), (-0.01, "--"), (0, ":")): ax.axhline(yv, ls=ls, color="k", lw=0.7)
    ax.axvline(5.4, color="gray", ls="-.", lw=1); ax.text(0.03, 0.85, f"$z={zz:.2f}$", transform=ax.transAxes, fontsize=14)
leg = axs[-1]; leg.axis("off"); axs[5].tick_params(labelbottom=True)
h, l = axs[0].get_legend_handles_labels(); leg.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.75), fontsize=13, title="solid: L1O median, band $\\sigma_{68}$\ndashed: mpg_seed   dotted: mpg_reio", title_fontsize=12)
for ax in axs[5:6]: ax.set_xlabel(r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", fontsize=15)
axs[10].set_xlabel(r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", fontsize=15); axs[10].tick_params(labelbottom=True)
fig.text(0.07, 0.5, "P1D emulator / baseline fit $-1$", va="center", rotation="vertical", fontsize=16)
fig.suptitle("GP options, all rescalings in training: leave-one-simulation-out at original mean flux, mpg_seed, mpg_reio", fontsize=14)
out = "/global/homes/j/jjchaves/claude_figures/gp_options_l1o_seed_reio" + ("_" + "_".join(show) if len(sys.argv) > 1 else "") + ".png"; fig.savefig(out, dpi=80, bbox_inches="tight"); print(out)
