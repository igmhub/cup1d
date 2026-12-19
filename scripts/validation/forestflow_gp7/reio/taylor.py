"""First-order extrapolation from the training snapshot closest to mpg_reio's regime (similar sigT, lowest gamma) to
mpg_reio, with the best GP's exact Jacobian at that snapshot. Coefficients(reio) ~ y(anchor) + J (x_reio - x_anchor);
P1D always with mpg_reio's linear power and f(z). Per-input contributions, Taylor vs GP vs truth (mpg_reio baseline fit)."""
import sys, dataclasses, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch
from forestflow.plots.style import apply_house_style
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; CFG = "loop_2.5"
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True)); ph = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", allow_pickle=True).item()
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
rb = SnapshotBatch(**{f.name: C["r_" + f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C["r_fz"]))
x, rx, train, rz, sims, om, osd, y = C["x"], C["rx"], C["train"], C["reio_z"], C["sims"], C["om"], C["osd"], C["y_joint"]
z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]]); P, RP = ph["P"], ph["RP"]
H = np.load(f"{G2}/res_{CFG}.npz", allow_pickle=True)["hyper"].item(); X = x[train]
W = cho_solve(cho_factor(H["c"] * kernel_matrix(X, X, H["ell"], 1.0, H["kern"]) + (H["alpha"] + JITTER) * np.eye(len(X)), lower=True), y[train])
gp = lambda xq: H["c"] * kernel_matrix(jnp.atleast_2d(xq), jnp.asarray(X), jnp.asarray(H["ell"]), 1.0, H["kern"], xp=jnp) @ jnp.asarray(W)
jac = jax.jit(jax.jacfwd(lambda xq: gp(xq)[0]))          # (8 coefficients, 6 inputs)
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
def lnp1d(T, i):
    _, p1 = predict_batch(geo, rb.select([i] * len(T)), phys(np.atleast_2d(T))); return np.log(p1)
IN = ["D2p", "n_p", "mF", "sigT", "gamma", "kF"]; k = geo.k1d; m = k < 5.6; ks = (k >= 3) & (k < 5.5)
apply_house_style(); fig, axs = plt.subplots(2, 3, figsize=(18, 9.5), gridspec_kw={"hspace": 0.32, "wspace": 0.2})
for c, ZQ in enumerate((2.5, 2.75, 3.0)):
    i = int(np.flatnonzero(np.isclose(rz, ZQ))[0])
    cand = np.flatnonzero(train & (resc == 0) & (sims != "mpg_central") & (abs(P[:, 3] / RP[i, 3] - 1) < 0.03) & (abs(P[:, 0] / RP[i, 0] - 1) < 0.15))
    j0 = cand[np.argmin(P[cand, 4])]                                   # similar sigT and D2p (15%), lowest gamma
    rows = np.flatnonzero(train & (sims == sims[j0]) & np.isclose(z, z[j0])); j = rows[np.argmin(abs(P[rows, 2] - RP[i, 2]))]   # closest mF rescaling
    dx = rx[i] - x[j]; J = np.asarray(jac(jnp.asarray(x[j])))
    base = lnp1d(y[j][None], i)[0]; truth = np.log(C["rfit"][i])
    contrib = {n: lnp1d((y[j] + J[:, a] * dx[a])[None], i)[0] - base for a, n in enumerate(IN)}
    taylor = lnp1d((y[j] + J @ dx)[None], i)[0]; gpr = lnp1d(np.asarray(gp(jnp.asarray(rx[i]))), i)[0]
    print(f"mpg_reio z={ZQ}: sigT={RP[i,3]:.4f} gamma={RP[i,4]:.3f} mF={RP[i,2]:.3f} D2p={RP[i,0]:.3f} kF={RP[i,5]:.2f}")
    print(f"   anchor {sims[j]} z={z[j]:.2f} resc{resc[j]}: sigT={P[j,3]:.4f} gamma={P[j,4]:.3f} mF={P[j,2]:.3f} D2p={P[j,0]:.3f} kF={P[j,5]:.2f}; "
          f"dx (std units) " + " ".join(f"{n}{v:+.2f}" for n, v in zip(IN, dx)))
    r = lambda a: 100 * np.sqrt(np.mean((np.exp(a - truth) - 1)[ks] ** 2))
    print(f"   rms k3-5.5 vs truth: first-order Taylor from anchor {r(taylor):.1f}%   GP at mpg_reio {r(gpr):.1f}%   anchor without any change {r(base):.1f}%")
    print("   contribution to ln P1D at k=5 by input: " + " ".join(f"{n} {contrib[n][np.argmin(abs(k-5))]:+.3f}" for n in IN)
          + f"  | sum {taylor[np.argmin(abs(k-5))]-base[np.argmin(abs(k-5))]:+.3f}  GP {gpr[np.argmin(abs(k-5))]-base[np.argmin(abs(k-5))]:+.3f}  true {truth[np.argmin(abs(k-5))]-base[np.argmin(abs(k-5))]:+.3f}")
    ax = axs[0, c]
    for a, n in enumerate(IN):
        ax.plot(k[m], contrib[n][m], color=f"C{a}", lw=1.2, label=f"{n} ({dx[a]:+.2f})")
    ax.plot(k[m], (taylor - base)[m], "k--", lw=2, label="first-order total"); ax.plot(k[m], (gpr - base)[m], color="0.5", lw=2, label="GP at mpg_reio")
    ax.plot(k[m], (truth - base)[m], "k", lw=2.5, label="true change")
    ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.6); ax.set_title(f"mpg_reio z={ZQ} from {sims[j]} z={z[j]:.2f} (sigT {P[j,3]:.3f}, gamma {P[j,4]:.2f})", fontsize=10)
    ax.set_xlabel(r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", fontsize=12); ax.legend(fontsize=8, ncol=2)
    if c == 0: ax.set_ylabel(r"change in $\ln P_{1D}$ from the anchor", fontsize=12)
    ax = axs[1, c]
    ax.plot(k[m], (np.exp(taylor - truth) - 1)[m], "k--", lw=2, label="first-order from anchor"); ax.plot(k[m], (np.exp(gpr - truth) - 1)[m], color="0.5", lw=2, label="GP at mpg_reio")
    ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-0.15, 0.15); ax.axvline(5.4, color="gray", ls="-.", lw=1)
    ax.set_xlabel(r"$k_\parallel\, [\mathrm{Mpc}^{-1}]$", fontsize=12); ax.set_title("prediction / truth $-1$", fontsize=11)
    if c == 0: ax.legend(fontsize=9)
fig.suptitle("First-order extrapolation with the GP's derivatives at the training snapshot with similar $\\Delta^2_p$ and $\\sigma_T$ and lowest $\\gamma$ (dx in standardized inputs)", fontsize=12)
out = "/global/homes/j/jjchaves/claude_figures/reio_taylor_from_lowgamma_sameD2p.png"; fig.savefig(out, dpi=80, bbox_inches="tight"); print(out)
