"""Ray test for mpg_reio: along the straight line from the centre of the training set (s=0) to mpg_reio (s=1),
emulated ln P1D(s) (best GP loop_2.5, mpg_reio's linear power and f(z)); polynomial fits to the GP over s in [0, S_FIT]
extrapolated to s=1, compared with the GP and with the truth (mpg_reio's baseline Arinyo fit)."""
import sys, dataclasses, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch
from forestflow.plots.style import apply_house_style
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; CFG = "loop_2.5"; S_FIT = 0.6
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True))
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
rb = SnapshotBatch(**{f.name: C["r_" + f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C["r_fz"]))
x, rx, train, rz, om, osd = C["x"], C["rx"], C["train"], C["reio_z"], C["om"], C["osd"]
H = np.load(f"{G2}/res_{CFG}.npz", allow_pickle=True)["hyper"].item(); X = x[train]
W = cho_solve(cho_factor(H["c"] * kernel_matrix(X, X, H["ell"], 1.0, H["kern"]) + (H["alpha"] + JITTER) * np.eye(len(X)), lower=True), C["y_joint"][train])
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
def in_hull(q):
    n = len(X); return linprog(np.zeros(n), A_eq=np.r_[X.T, np.ones((1, n))], b_eq=np.r_[q, 1], bounds=(0, None), method="highs").status == 0
centre = np.median(X, 0); k = geo.k1d; S = np.linspace(0, 1.3, 66); fit = S <= S_FIT + 1e-9
ik = [int(np.argmin(abs(k - kk))) for kk in (1.0, 3.0, 5.0)]; ks = (k >= 3) & (k < 5.5); m = k < 5.6
apply_house_style(); fig, axs = plt.subplots(2, 3, figsize=(17, 9), gridspec_kw={"hspace": 0.3, "wspace": 0.2})
for c, ZQ in enumerate((2.0, 3.0, 4.0)):
    i = int(np.flatnonzero(np.isclose(rz, ZQ))[0]); xt = rx[i]; dist = np.linalg.norm(xt - centre)
    Xs = centre + S[:, None] * (xt - centre)
    _, p1 = predict_batch(geo, rb.select([i] * len(S)), phys(H["c"] * kernel_matrix(Xs, X, H["ell"], 1.0, H["kern"]) @ W))
    L = np.log(p1); truth = np.log(C["rfit"][i]); s1 = int(np.argmin(abs(S - 1)))
    out = np.array([not in_hull(q) for q in Xs]); s_exit = S[np.argmax(out)] if out.any() else np.nan
    polys = {deg: np.array([np.polyval(np.polyfit(S[fit], L[fit, j], deg), S) for j in range(len(k))]).T for deg in (1, 2)}
    ax = axs[0, c]
    for j, (kk, idx) in enumerate(zip((1, 3, 5), ik)):
        ax.plot(S * dist, L[:, idx] - truth[idx], color=f"C{j}", lw=2, label=f"GP, k={kk}")
        ax.plot(S * dist, polys[2][:, idx] - truth[idx], color=f"C{j}", lw=1.2, ls="--", label="quadratic fit s<0.6" if j == 0 else None)
        ax.plot(S * dist, polys[1][:, idx] - truth[idx], color=f"C{j}", lw=1.0, ls=":", label="linear fit s<0.6" if j == 0 else None)
    ax.axvline(dist, color="k", lw=1); ax.axvline(S_FIT * dist, color="gray", lw=0.8, ls="-.")
    if np.isfinite(s_exit): ax.axvspan(s_exit * dist, S[-1] * dist, color="0.88", zorder=0)
    ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("distance from the training centre (standardized inputs)", fontsize=11)
    ax.set_title(f"mpg_reio z={ZQ:.0f}: ray from centre (s=0) to mpg_reio (solid line)", fontsize=11)
    if c == 0: ax.set_ylabel(r"$\ln P_{1D}$(along ray) $-\ln P_{1D}$(mpg_reio truth)", fontsize=12); ax.legend(fontsize=9)
    ax = axs[1, c]
    ax.plot(k[m], (np.exp(L[s1] - truth) - 1)[m], "k", lw=2, label="GP")
    ax.plot(k[m], (np.exp(polys[2][s1] - truth) - 1)[m], "C3", lw=1.6, ls="--", label="quadratic trend from s<0.6")
    ax.plot(k[m], (np.exp(polys[1][s1] - truth) - 1)[m], "C2", lw=1.4, ls=":", label="linear trend from s<0.6")
    ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-0.12, 0.12); ax.axvline(5.4, color="gray", ls="-.", lw=1)
    ax.set_xlabel(r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", fontsize=13); ax.set_title(f"at mpg_reio z={ZQ:.0f}: prediction / truth $-1$", fontsize=11)
    if c == 0: ax.legend(fontsize=9)
    r = lambda a: 100 * np.sqrt(np.mean((np.exp(a - truth) - 1)[ks] ** 2))
    print(f"z={ZQ}: distance {dist:.2f}, leaves hull at s={s_exit:.2f}; rms k3-5.5 at mpg_reio: GP {r(L[s1]):.1f}%  quadratic {r(polys[2][s1]):.1f}%  linear {r(polys[1][s1]):.1f}%")
fig.suptitle("Does the inner trend of the emulator (s < 0.6) extrapolate to mpg_reio better than the GP? grey: outside the training hull", fontsize=13)
out = "/global/homes/j/jjchaves/claude_figures/reio_ray_trend.png"; fig.savefig(out, dpi=80, bbox_inches="tight"); print(out)
