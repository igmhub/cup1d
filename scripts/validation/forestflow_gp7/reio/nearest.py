"""Closest training snapshot to mpg_reio at z (default 3) in (Delta2_p, n_p, sigT, gamma, kF), any sim/z, standardized
inputs; mF matched by interpolating ln P1D (and ln P3D) linearly in mF between that snapshot's mean-flux rescalings.
Compare the measured P1D and P3D."""
import sys, dataclasses, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch
from forestflow.plots.style import apply_house_style
ZQ = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
C = dict(np.load("/pscratch/sd/j/jjchaves/ff_small_scales/gp2/cache.npz", allow_pickle=True))
ph = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", allow_pickle=True).item(); P, RP = ph["P"], ph["RP"]
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
x, rx, train, rz, sims = C["x"], C["rx"], C["train"], C["reio_z"], C["sims"]
z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]])
IN = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]; use = [0, 1, 3, 4, 5]
i = int(np.flatnonzero(np.isclose(rz, ZQ))[0])
cand = train & (resc == 0) & (sims != "mpg_seed")
d = np.sqrt(((x[:, use] - rx[i, use]) ** 2).sum(1)); d[~cand] = np.inf
best = np.argsort(d)[:5]
print(f"mpg_reio z={ZQ}: " + "  ".join(f"{n}={v:.4g}" for n, v in zip(IN, RP[i])))
print("closest training snapshots (standardized distance, no mF):")
for j in best:
    print(f"  {sims[j]:12s} z={z[j]:.2f} d={d[j]:.2f}  " + "  ".join(f"{n}={v:.4g}" for n, v in zip(IN, P[j])))
k = geo.k1d; p1r = C["r_p1d"][i]; e1r = C["r_std1"][i]
def mf_interp(j, arr):
    """ln-interpolate arr rows of snapshot j's rescalings to mpg_reio's mF."""
    rows = np.flatnonzero(train & (sims == sims[j]) & np.isclose(z, z[j]))
    mf = P[rows, 2]; o = np.argsort(mf); mf, rows = mf[o], rows[o]; t = RP[i, 2]
    a = np.clip(np.searchsorted(mf, t), 1, len(mf) - 1); w = (t - mf[a - 1]) / (mf[a] - mf[a - 1])
    return np.exp((1 - w) * np.log(arr[rows[a - 1]]) + w * np.log(arr[rows[a]])), (mf[a - 1], mf[a], t)
apply_house_style()
fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True, gridspec_kw={"height_ratios": [1.4, 1], "hspace": 0.05})
m = k < 5.6
ax[0].errorbar(k[m], (k * p1r / np.pi)[m], (k * e1r / np.pi)[m], fmt="o", ms=3, color="k", label=f"mpg_reio z={ZQ}")
ax[1].fill_between(k[m], -(e1r / p1r)[m], (e1r / p1r)[m], color="0.85", label="mpg_reio error")
for c, j in enumerate(best[:3]):
    p1, (a, b_, t) = mf_interp(j, C["p1d"])
    lab = f"{sims[j]} z={z[j]:.2f} (mF {a:.3f}-{b_:.3f} -> {t:.3f})" + ("  extrapolated" if not a <= t <= b_ else "")
    ax[0].plot(k[m], (k * p1 / np.pi)[m], color=f"C{c}", lw=1.8 if c == 0 else 1, label=lab)
    ax[1].plot(k[m], (p1 / p1r - 1)[m], color=f"C{c}", lw=1.8 if c == 0 else 1)
    if c == 0:
        s = (k >= 3) & (k < 5.5); print(f"closest: P1D ratio-1 k1-3 mean {np.mean((p1/p1r-1)[(k>=1)&(k<3)])*100:+.1f}%, k3-5.5 mean {np.mean((p1/p1r-1)[s])*100:+.1f}%; mF bracket {a:.3f}-{b_:.3f} target {t:.3f}")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylabel(r"$k_\parallel P_{1D}/\pi$", fontsize=15); ax[0].legend(fontsize=9)
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_ylim(-0.15, 0.15); ax[1].axvline(5.4, color="gray", ls="-.", lw=1)
ax[1].set_ylabel("closest / mpg_reio $-1$", fontsize=14); ax[1].set_xlabel(r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", fontsize=15)
fig.suptitle("Measured P1D: mpg_reio vs closest training snapshots in ($\\Delta^2_p$, $n_p$, $\\sigma_T$, $\\gamma$, $k_F$), mF interpolated", fontsize=11)
out = f"/global/homes/j/jjchaves/claude_figures/reio_nearest_z{ZQ:.1f}.png"; fig.savefig(out, dpi=85, bbox_inches="tight"); print(out)
