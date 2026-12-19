"""Smoothness of the emulator's derivatives (best GP, loop_2.5): along straight rays in input space from the centre of
the training set to targets (mpg_reio snapshots, training snapshots at the edge), continued 30% past the target, the
exact directional derivative d ln P1D(k)/ds at k = 1, 3, 5 /Mpc (linear power and f(z) fixed to the target's).
s = 0 centre, s = 1 target; shaded: outside the training hull."""
import sys, dataclasses, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, model_one, _as_dict
from forestflow.plots.style import apply_house_style
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; CFG = sys.argv[1] if len(sys.argv) > 1 else "loop_2.5"
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True))
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
x, rx, train, sims, rz = C["x"], C["rx"], C["train"], C["sims"], C["reio_z"]
z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]])
H = np.load(f"{G2}/res_{CFG}.npz", allow_pickle=True)["hyper"].item(); X = x[train]
K = H["c"] * kernel_matrix(X, X, H["ell"], 1.0, H["kern"]) + (H["alpha"] + JITTER) * np.eye(len(X))
W = jnp.asarray(cho_solve(cho_factor(K, lower=True), C["y_joint"][train])); Xj = jnp.asarray(X)
om, osd = jnp.asarray(C["om"]), jnp.asarray(C["osd"]); gj = _as_dict(geo, jnp); k = geo.k1d
ik = [int(np.argmin(abs(k - kk))) for kk in (1.0, 3.0, 5.0)]
def lnp1d(xq, linP3, linP1, fz):
    t = H["c"] * kernel_matrix(xq[None], Xj, jnp.asarray(H["ell"]), 1.0, H["kern"], xp=jnp)[0] @ W
    p = t * osd + om; p = p.at[0].set(-jnp.exp(p[0])).at[4].set(jnp.exp(p[4]))
    return jnp.log(model_one(gj, p, linP3, linP1, fz, xp=jnp)[1])[jnp.asarray(ik)]
def in_hull(q):
    n = len(X); return linprog(np.zeros(n), A_eq=np.r_[X.T, np.ones((1, n))], b_eq=np.r_[q, 1], bounds=(0, None), method="highs").status == 0
centre = np.median(X, 0); assert in_hull(centre)
t0 = train & (resc == 0) & (sims != "mpg_central")
IN = ["D2p", "np", "mF", "sigT", "gamma", "kF"]
targets = [(f"mpg_reio z={zz}", rx[np.flatnonzero(np.isclose(rz, zz))[0]], "r", np.flatnonzero(np.isclose(rz, zz))[0]) for zz in (2.5, 2.75, 3.0, 3.5)]
for col, fn, name in ((3, np.argmax, "max sigT"), (3, np.argmin, "min sigT"), (4, np.argmax, "max gamma"), (4, np.argmin, "min gamma"),
                      (5, np.argmax, "max kF"), (0, np.argmax, "max D2p")):
    j = np.flatnonzero(t0)[fn(x[t0, col])]; targets.append((f"{name}: {sims[j]} z={z[j]:.2f}", x[j], "b", j))
j = np.flatnonzero(train)[np.argmax(x[train, 2])]; targets.append((f"max mF: {sims[j]} z={z[j]:.2f} resc{resc[j]}", x[j], "b", j))
S = np.linspace(0, 1.3, 53)
apply_house_style(); fig, axs = plt.subplots(6, 2, figsize=(15, 17), sharex=True, gridspec_kw={"hspace": 0.12, "wspace": 0.18}); axs = axs.T.reshape(-1)
for ax, (name, xt, src, j) in zip(axs, targets):
    lp = (C["r_linP3"], C["r_linP1"], C["r_fz"]) if src == "r" else (C["linP3"], C["linP1"], C["fz"])
    args = [jnp.asarray(a[j]) for a in lp]; dvec = jnp.asarray(xt - centre)
    f = jax.jit(lambda s: jax.jvp(lambda u: lnp1d(jnp.asarray(centre) + u * dvec, *args), (s,), (1.0,))[1])
    D = np.array([np.asarray(f(jnp.asarray(s))) for s in S])
    out = np.array([not in_hull(centre + s * (xt - centre)) for s in S])
    for c, kk in enumerate((1, 3, 5)):
        ax.plot(S, D[:, c], color=f"C{c}", lw=1.8, label=f"k = {kk} /Mpc")
    yl = ax.get_ylim(); ax.fill_between(S, yl[0], yl[1], where=out, color="0.85", step="mid", zorder=0); ax.set_ylim(yl)
    ax.axvline(1, color="k", ls="--", lw=1); ax.axhline(0, color="k", lw=0.6)
    ax.set_title(name + "   [" + " ".join(f"{n}{v:+.1f}" for n, v in zip(IN, xt - centre)) + "]", fontsize=9)
    jump = np.abs(np.diff(D, axis=0)).max(0) / (np.abs(D).max(0) + 1e-9)
    print(f"{name:40s} exits hull at s={S[np.argmax(out)] if out.any() else np.nan:.2f}; dlnP/ds at s=0.5/1.0/1.3 (k=5): {D[20,2]:+.3f} {D[40,2]:+.3f} {D[52,2]:+.3f}")
axs[0].legend(fontsize=10)
axs[-1].axis("off")
for ax in (axs[5], axs[10]): ax.set_xlabel("s (0 = centre of training set, 1 = target)", fontsize=12)
fig.text(0.07, 0.5, r"$d\ln P_{1D}/ds$ along the ray", va="center", rotation="vertical", fontsize=15)
fig.suptitle(f"Emulator derivative along rays from the centre ({CFG}); grey: outside the training hull; title: target - centre (standardized inputs)", fontsize=12)
out = f"/global/homes/j/jjchaves/claude_figures/emulator_derivative_rays_{CFG}.png"; fig.savefig(out, dpi=75, bbox_inches="tight"); print(out)
