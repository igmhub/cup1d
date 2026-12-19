"""mpg_reio filtering scale from the Puchwein+19 T0(z) history (Fig. 6, digitized by eye), no tuned z_rei.
Curves: fiducial (non-equilibrium) and equivalent-equilibrium (the TREECOOL for codes in ionization equilibrium).
Above z=4.5 the digitized curve is rescaled to mpg_reio's own T0(4.5); below, the simulation's snapshots are used.
Then predict mpg_reio with the 7-input GPs (const and trei conventions) and compare with the z_rei scan."""
import dataclasses, numpy as np
from scipy.linalg import cho_factor, cho_solve
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; R = "/pscratch/sd/j/jjchaves/ff_small_scales/reio"
# digitized Fig. 6 (z, T0 [K])
FID = np.array([[15.2, 0], [14, 1800], [13, 3200], [12, 4600], [11, 5800], [10, 6900], [9, 8000], [8, 9200], [7, 10500], [6.2, 12100], [5.5, 10600], [4.8, 9900], [4.5, 10000], [4, 11500], [3.5, 14000], [3, 16400], [2.5, 13500], [2, 11000]])
EQ = np.array([[15.2, 0], [14, 300], [13, 600], [12, 1000], [11, 1600], [10, 2500], [9, 3600], [8, 5200], [7, 8000], [6.2, 12100], [5.5, 10300], [4.8, 9700], [4.5, 9900], [4, 11500], [3.5, 14000], [3, 16000], [2.5, 13500], [2, 11000]])
a = GadgetArchive3D(average="both"); E = a.get_testing_data("mpg_reio")
hist = {float(e["z"]): float(e["T0"]) for e in E}; cp = E[0]["cosmo_params"]
zs = np.array(sorted(hist)); T = np.array([hist[q] for q in zs])
print("mpg_reio T0 snapshots:", " ".join(f"{q:.2f}:{t:.0f}" for q, t in zip(zs, T)))
print("Fig. 6 eq.-eq. at the same z:", " ".join(f"{np.interp(q, EQ[::-1, 0], EQ[::-1, 1]):.0f}" for q in zs))
KB, MP, MU = 1.380649e-23, 1.67262192e-27, 0.59; H0 = cp["H0"]; om = (cp["omch2"] + cp["ombh2"]) / (H0 / 100) ** 2
def kfilt(z, curve):
    ag = np.linspace(1 / 16.2, 1 / (1 + z), 6000); zg = 1 / ag - 1; Tg = np.interp(zg, zs, T); hi = zg > zs.max()
    Tc = np.interp(zg, curve[::-1, 0], curve[::-1, 1], right=0.0); Tg[hi] = Tc[hi] * T[-1] / np.interp(zs.max(), curve[::-1, 0], curve[::-1, 1])
    kJm2 = 5 / 3 * KB * Tg / (MU * MP) / 1e6 * ag / (1.5 * om * H0 ** 2); af = ag[-1]
    return 1 / np.sqrt(3 / af * np.trapezoid(kJm2 * (1 - np.sqrt(ag / af)), ag))
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True)); kc = np.load(f"{R}/kfilt_conv.npy", allow_pickle=True).item()
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
rb = SnapshotBatch(**{f.name: C["r_" + f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C["r_fz"]))
train, om_, osd = C["train"], C["om"], C["osd"]; k = geo.k1d; ks, k13 = (k >= 3) & (k < 5.5), (k >= 1) & (k < 3); oz = np.argsort(C["reio_z"])
def phys(t):
    p = t * osd + om_; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
for cname, curve in (("eq.-eq.", EQ), ("fiducial", FID)):
    kr = np.array([kfilt(float(q), curve) for q in C["reio_z"]])
    for cv in ("const", "trei"):
        eqz = [kc["reio_grid"][np.argmin(abs(kc[f"reio_{cv}"][:, i] - kr[i]))] for i in range(len(kr))]
        q = np.log(kc[f"rows_{cv}"]); m0, s0 = q[train].mean(), q[train].std(); x = np.column_stack([C["x"], (q - m0) / s0])
        H = np.load(f"{G2}/res_loop_2.5_kfilt_conv_{cv}.npz", allow_pickle=True)["hyper"].item(); X = x[train]
        W = cho_solve(cho_factor(kernel_matrix(X, X, H["ell"], 1.0, H["kern"]) + (H["alpha"] + JITTER) * np.eye(len(X)), lower=True), C["y_joint"][train])
        rx = np.column_stack([C["rx"], (np.log(kr) - m0) / s0])
        _, p1 = predict_batch(geo, rb, phys(kernel_matrix(rx, X, H["ell"], 1.0, H["kern"]) @ W)); r = p1 / C["rfit"] - 1
        print(f"{cname:9s} history, GP trained with '{cv}': k1-3 {100*np.sqrt(np.mean(r[:, k13]**2)):.2f}%  k3-5.5 {100*np.sqrt(np.mean(r[:, ks]**2)):.2f}%;"
              f" per z (2.0..4.5): " + " ".join(f"{v:.1f}" for v in 100 * np.sqrt(np.mean(r[:, ks] ** 2, 1))[oz])
              + f"; equivalent z_rei per z: " + " ".join(f"{eqz[i]:.1f}" for i in oz))
