"""Checks of the 7-input GP (shared Matern-5/2, P1D-LOO hyperparameters; inputs + filtering kF from T0(z) with each
simulation's z_rei): (1) d lnP1D/d(measured kF) and d/d(filtering kF) at k=5 per z; (2) edge simulations: fraction of a
simulation's snapshots outside the hull of the OTHER simulations, and per-simulation leave-one-out errors for the
current GP, the 6-input GP and the 7-input GP; (3) derivative along rays (training edge targets + mpg_reio, z_r 9)."""
import dataclasses, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, model_one, _as_dict
from forestflow.plots.style import apply_house_style
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; R = "/pscratch/sd/j/jjchaves/ff_small_scales/reio"
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True)); kf = np.load(f"{R}/kfilt.npy", allow_pickle=True).item()
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
train, sims = C["train"], C["sims"]; z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]])
q, rq = np.log(kf["rows_zrei"]), np.log(kf["reio_zrei9"]); m0, s0 = q[train].mean(), q[train].std()
x = np.column_stack([C["x"], (q - m0) / s0]); rx = np.column_stack([C["rx"], (rq - m0) / s0])
H = np.load(f"{G2}/res_loop_2.5_kfilt_add_ei7.8.npz", allow_pickle=True)["hyper"].item(); X = x[train]
W = jnp.asarray(cho_solve(cho_factor(kernel_matrix(X, X, H["ell"], 1.0, H["kern"]) + (H["alpha"] + JITTER) * np.eye(len(X)), lower=True), C["y_joint"][train]))
om, osd, gj, k = jnp.asarray(C["om"]), jnp.asarray(C["osd"]), _as_dict(geo, jnp), geo.k1d
ik = jnp.asarray([int(np.argmin(abs(k - kk))) for kk in (1.0, 3.0, 5.0)])
IN = ["D2p", "n_p", "mF", "sigT", "gamma", "kF", "kF_filt"]
print("7-input GP length scales:", dict(zip(IN, np.round(H["ell"], 1))), "alpha", f"{H['alpha']:.1e}")
def f(xq, linP3, linP1, fz):
    t = kernel_matrix(xq[None], jnp.asarray(X), jnp.asarray(H["ell"]), 1.0, H["kern"], xp=jnp)[0] @ W
    p = t * osd + om; p = p.at[0].set(-jnp.exp(p[0])).at[4].set(jnp.exp(p[4]))
    return jnp.log(model_one(gj, p, linP3, linP1, fz, xp=jnp)[1])[ik]
# (1) derivatives at every training snapshot (original mF)
rows = np.flatnonzero(train & (resc == 0) & (sims != "mpg_central"))
D = np.asarray(jax.jit(jax.vmap(jax.jacfwd(f)))(*(jnp.asarray(a[rows]) for a in (x, C["linP3"], C["linP1"], C["fz"]))))
print("\n(1) d lnP1D/d(input, 1 std) at k=5, median per z (fraction positive):")
for a in (3, 4, 5, 6):
    print(f"  {IN[a]:8s} " + " ".join(f"{zz:.2f}:{np.median(D[np.isclose(z[rows], zz), 2, a]):+.3f}({np.mean(D[np.isclose(z[rows], zz), 2, a] > 0):.1f})" for zz in sorted(set(z[rows]))))
# (2) edge simulations
def in_hull(P, qq):
    n = len(P); return linprog(np.zeros(n), A_eq=np.r_[P.T, np.ones((1, n))], b_eq=np.r_[qq, 1], bounds=(0, None), method="highs").status == 0
groups = sorted({s for s in sims[train] if s[4:].isdigit()}, key=lambda s: int(s[4:]))
frac = {}
for g in groups:
    others = x[train & (sims != g)]; mine = np.flatnonzero(train & (sims == g) & (resc == 0))
    frac[g] = np.mean([not in_hull(others, x[i]) for i in mine])
ks = (k >= 3) & (k < 5.5); k13 = (k >= 1) & (k < 3)
def per_sim(name):
    d = np.load(f"{G2}/res_{name}.npz", allow_pickle=True); S = d["l1o_sims"]
    return {g: (100 * np.sqrt(np.mean(d["l1o"][S == g][:, k13] ** 2)), 100 * np.sqrt(np.mean(d["l1o"][S == g][:, ks] ** 2))) for g in groups}
M = {"current": per_sim("cur_fixp3d"), "6 inputs": per_sim("loop_2.5"), "7 inputs": per_sim("loop_2.5_kfilt_add_ei7.8")}
edge = [g for g in groups if frac[g] >= 0.5]; inner = [g for g in groups if frac[g] < 0.5]
print(f"\n(2) edge simulations (>= 50% of snapshots outside the hull of the others, 7-input space): {len(edge)} of 30")
print("   sim      outside  | L1O rms k1-3 / k3-5.5:  current | 6 inputs | 7 inputs")
for g in sorted(groups, key=lambda g: -frac[g]):
    print(f"   {g:8s} {frac[g]:5.2f}   | " + " | ".join(f"{M[m][g][0]:4.2f}/{M[m][g][1]:4.2f}" for m in M))
for lab, grp in (("edge", edge), ("interior", inner)):
    print(f"   {lab:8s} median k3-5.5: " + "  ".join(f"{m} {np.median([M[m][g][1] for g in grp]):.2f}" for m in M) + f"   max: " + "  ".join(f"{m} {max(M[m][g][1] for g in grp):.2f}" for m in M))
# (3) rays
def in_hull_t(qq): return in_hull(X, qq)
centre = np.median(X, 0); assert in_hull_t(centre)
t0 = train & (resc == 0) & (sims != "mpg_central")
targets = [(f"mpg_reio z={zz} (z_r 9)", rx[np.flatnonzero(np.isclose(C["reio_z"], zz))[0]], "r", np.flatnonzero(np.isclose(C["reio_z"], zz))[0]) for zz in (2.5, 3.0)]
for col, fn, name in ((3, np.argmax, "max sigT"), (3, np.argmin, "min sigT"), (4, np.argmax, "max gamma"), (4, np.argmin, "min gamma"), (5, np.argmax, "max kF"),
                      (6, np.argmin, "min kF_filt"), (0, np.argmax, "max D2p")):
    j = np.flatnonzero(t0)[fn(x[t0, col])]; targets.append((f"{name}: {sims[j]} z={z[j]:.2f}", x[j], "b", j))
j = np.flatnonzero(train)[np.argmax(x[train, 2])]; targets.append((f"max mF: {sims[j]} z={z[j]:.2f} resc{resc[j]}", x[j], "b", j))
S = np.linspace(0, 1.3, 53)
apply_house_style(); fig, axs = plt.subplots(5, 2, figsize=(15, 15), sharex=True, gridspec_kw={"hspace": 0.18, "wspace": 0.15}); axs = axs.T.reshape(-1)
rough = {}
for ax, (name, xt, src, j) in zip(axs, targets):
    lp = (C["r_linP3"], C["r_linP1"], C["r_fz"]) if src == "r" else (C["linP3"], C["linP1"], C["fz"])
    args = [jnp.asarray(a[j]) for a in lp]; dvec = jnp.asarray(xt - centre)
    g1 = jax.jit(lambda s: jax.jvp(lambda u: f(jnp.asarray(centre) + u * dvec, *args), (s,), (1.0,))[1])
    Dr = np.array([np.asarray(g1(jnp.asarray(s))) for s in S]); out = np.array([not in_hull_t(centre + s * (xt - centre)) for s in S])
    for c, kk in enumerate((1, 3, 5)): ax.plot(S, Dr[:, c], color=f"C{c}", lw=1.8, label=f"k = {kk} /Mpc")
    yl = ax.get_ylim(); ax.fill_between(S, yl[0], yl[1], where=out, color="0.85", step="mid", zorder=0); ax.set_ylim(yl)
    ax.axvline(1, color="k", ls="--", lw=1); ax.axhline(0, color="k", lw=0.6); ax.set_title(name, fontsize=10)
    inside = ~out; d2 = np.diff(Dr[inside, 2], 2) if inside.sum() > 3 else np.array([0.0])
    rough[name] = np.sqrt(np.mean(d2 ** 2)) / (np.abs(Dr[inside, 2]).mean() + 1e-9)
axs[0].legend(fontsize=10)
for ax in (axs[4], axs[9]): ax.set_xlabel("s (0 = centre of training set, 1 = target)", fontsize=12)
fig.text(0.07, 0.5, r"$d\ln P_{1D}/ds$ along the ray", va="center", rotation="vertical", fontsize=15)
fig.suptitle("7-input GP: derivative along rays from the centre; grey: outside the training hull", fontsize=13)
out = "/global/homes/j/jjchaves/claude_figures/emulator_derivative_rays_7inputs.png"; fig.savefig(out, dpi=75, bbox_inches="tight"); print(out)
print("(3) roughness of the k=5 derivative inside the hull (rms 2nd difference / mean |derivative|):")
for n_, v in rough.items(): print(f"   {n_:40s} {v:.3f}")
