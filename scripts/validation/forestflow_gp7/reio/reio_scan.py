"""mpg_reio error vs its effective z_rei, for the 7-input GP trained with each T0 convention (full training set)."""
import dataclasses, numpy as np
from scipy.linalg import cho_factor, cho_solve
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; R = "/pscratch/sd/j/jjchaves/ff_small_scales/reio"
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True)); kc = np.load(f"{R}/kfilt_conv.npy", allow_pickle=True).item()
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
rb = SnapshotBatch(**{f.name: C["r_" + f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C["r_fz"]))
train, om, osd = C["train"], C["om"], C["osd"]; k = geo.k1d; ks, k13 = (k >= 3) & (k < 5.5), (k >= 1) & (k < 3); oz = np.argsort(C["reio_z"])
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
for cv in ("const", "trei", "linex"):
    q = np.log(kc[f"rows_{cv}"]); m0, s0 = q[train].mean(), q[train].std(); x = np.column_stack([C["x"], (q - m0) / s0])
    H = np.load(f"{G2}/res_loop_2.5_kfilt_conv_{cv}.npz", allow_pickle=True)["hyper"].item(); X = x[train]
    W = cho_solve(cho_factor(kernel_matrix(X, X, H["ell"], 1.0, H["kern"]) + (H["alpha"] + JITTER) * np.eye(len(X)), lower=True), C["y_joint"][train])
    res = []
    for ig, zr in enumerate(kc["reio_grid"]):
        rx = np.column_stack([C["rx"], (np.log(kc[f"reio_{cv}"][ig]) - m0) / s0])
        _, p1 = predict_batch(geo, rb, phys(kernel_matrix(rx, X, H["ell"], 1.0, H["kern"]) @ W)); r = p1 / C["rfit"] - 1
        res.append((zr, 100 * np.sqrt(np.mean(r[:, k13] ** 2)), 100 * np.sqrt(np.mean(r[:, ks] ** 2)), 100 * np.sqrt(np.mean(r[:, ks] ** 2, 1))[oz]))
    best = min(res, key=lambda t: t[2])
    print(f"{cv:6s} mpg_reio rms k3-5.5 vs z_rei: " + " ".join(f"{t[0]:.1f}:{t[2]:.1f}" for t in res[::2]))
    print(f"        best z_rei {best[0]:.2f}: k1-3 {best[1]:.2f}% k3-5.5 {best[2]:.2f}%; per z (2.0..4.5): " + " ".join(f"{v:.1f}" for v in best[3]))
