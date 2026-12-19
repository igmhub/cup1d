"""Does the emulator get the change between a training snapshot and mpg_reio right? For the closest training snapshot
whose mF rescalings bracket mpg_reio's mF: measured ratio (mF-interpolated) vs emulator ratio (GP at the snapshot's
inputs with mpg_reio's mF, and at mpg_reio's inputs; each with its own linear power)."""
import sys, dataclasses, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from forestflow.emulator.arinyo_gp_jax import covariance, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch
from forestflow.plots.style import apply_house_style
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; cfgs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["loop_2.5", "cur_fixp3d"]
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True)); ph = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", allow_pickle=True).item()
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
mk = lambda p: SnapshotBatch(**{f.name: C[p + f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C[p + "fz"]))
b, rb = mk(""), mk("r_")
x, rx, train, rz, sims, om, osd = C["x"], C["rx"], C["train"], C["reio_z"], C["sims"], C["om"], C["osd"]
z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]]); P, RP = ph["P"], ph["RP"]
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
k = geo.k1d; use = [0, 1, 3, 4, 5]
apply_house_style(); fig, axs = plt.subplots(2, 3, figsize=(17, 8), sharex=True, sharey=True, gridspec_kw={"hspace": 0.08, "wspace": 0.04}); axs = axs.reshape(-1)
for ip, ZQ in enumerate([2.25, 2.5, 2.75, 3.0, 3.25, 3.5]):
    i = int(np.flatnonzero(np.isclose(rz, ZQ))[0]); t = RP[i, 2]
    d = np.sqrt(((x[:, use] - rx[i, use]) ** 2).sum(1)); d[~(train & (resc == 0) & (sims != "mpg_seed"))] = np.inf
    for j in np.argsort(d):   # closest snapshot whose rescalings bracket mpg_reio's mF
        rows = np.flatnonzero(train & (sims == sims[j]) & np.isclose(z, z[j])); mf = P[rows, 2]
        if mf.min() <= t <= mf.max(): break
    o = np.argsort(mf); mf, rows = mf[o], rows[o]; a = np.clip(np.searchsorted(mf, t), 1, len(mf) - 1); w = (t - mf[a - 1]) / (mf[a] - mf[a - 1])
    meas = np.exp((1 - w) * np.log(C["p1d"][rows[a - 1]]) + w * np.log(C["p1d"][rows[a]])) / C["r_p1d"][i]
    xa = x[j].copy(); xa[2] = rx[i, 2]          # snapshot inputs with mpg_reio's mF
    ax = axs[ip]; m = k < 5.6
    ax.fill_between(k[m], -(C["r_std1"][i] / C["r_p1d"][i])[m], (C["r_std1"][i] / C["r_p1d"][i])[m], color="0.88")
    ax.plot(k[m], (meas - 1)[m], "k", lw=2.2, label="measured")
    for c, cfg in enumerate(cfgs):
        H = np.load(f"{G2}/res_{cfg}.npz", allow_pickle=True)["hyper"].item(); y = C["y_fixp3d"] if cfg == "cur_fixp3d" else C["y_joint"]
        lv = H.get("linear_var")
        K = H["c"] * covariance(x[train], x[train], H["ell"], 1.0, H["kern"], lv) + (H["alpha"] + JITTER) * np.eye(train.sum())
        wgt = cho_solve(cho_factor(K, lower=True), y[train])
        pred = H["c"] * covariance(np.array([xa, rx[i]]), x[train], H["ell"], 1.0, H["kern"], lv) @ wgt
        sa = b.select([j]); _, pa = predict_batch(geo, sa, phys(pred[:1])); _, pr = predict_batch(geo, rb.select([i]), phys(pred[1:]))
        emu = pa[0] / pr[0]
        ax.plot(k[m], (emu - 1)[m], color=f"C{c}", lw=1.6, label=f"emulator {cfg}")
        ax.plot(k[m], (pr[0] / C["r_p1d"][i] - 1)[m], color=f"C{c}", lw=1, ls=":", label=f"{cfg} at mpg_reio / measured" if ip == 0 else None)
        s = (k >= 3) & (k < 5.5)
        print(f"z={ZQ} vs {sims[j]} z={z[j]:.2f}: k3-5.5 mean ratio-1 measured {100*np.mean(meas[s]-1):+.1f}%  {cfg} {100*np.mean(emu[s]-1):+.1f}%   "
              f"(dsigT {100*(P[j,3]/RP[i,3]-1):+.1f}% dkF {100*(P[j,5]/RP[i,5]-1):+.1f}% dgamma {100*(P[j,4]/RP[i,4]-1):+.1f}% dD2p {100*(P[j,0]/RP[i,0]-1):+.1f}%)")
    ax.set_xscale("log"); ax.set_ylim(-0.15, 0.15); ax.axhline(0, color="k", lw=0.7); ax.axvline(5.4, color="gray", ls="-.", lw=1)
    ax.text(0.03, 0.88, f"mpg_reio z={ZQ:.2f} vs {sims[j]} z={z[j]:.2f}", transform=ax.transAxes, fontsize=11)
axs[0].legend(fontsize=9, loc="lower left")
for ax in axs[3:]: ax.set_xlabel(r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", fontsize=14)
fig.text(0.08, 0.5, "closest training snapshot / mpg_reio $-1$", va="center", rotation="vertical", fontsize=14)
fig.suptitle("P1D change from mpg_reio to its closest training snapshot (mF matched): measured vs emulated", fontsize=13)
out = "/global/homes/j/jjchaves/claude_figures/reio_derivative_test.png"; fig.savefig(out, dpi=80, bbox_inches="tight"); print(out)
