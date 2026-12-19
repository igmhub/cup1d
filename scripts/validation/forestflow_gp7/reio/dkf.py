"""Sign and size of the best GP's d ln P1D / d input at k = 1, 3, 5 /Mpc at every training snapshot (original mF), each
with its own linear power; per input, per redshift. Physical expectation for kF: positive at high k (less smoothing)."""
import dataclasses, numpy as np
from scipy.linalg import cho_factor, cho_solve
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, model_one, _as_dict
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True)); ph = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", allow_pickle=True).item()
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
x, train, sims = C["x"], C["train"], C["sims"]; z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]])
H = np.load(f"{G2}/res_loop_2.5.npz", allow_pickle=True)["hyper"].item(); X = x[train]
W = jnp.asarray(cho_solve(cho_factor(H["c"] * kernel_matrix(X, X, H["ell"], 1.0, H["kern"]) + (H["alpha"] + JITTER) * np.eye(len(X)), lower=True), C["y_joint"][train]))
om, osd, gj, k = jnp.asarray(C["om"]), jnp.asarray(C["osd"]), _as_dict(geo, jnp), geo.k1d
ik = jnp.asarray([int(np.argmin(abs(k - kk))) for kk in (1.0, 3.0, 5.0)])
std_phys = ph["P"][train].std(0)   # physical std of each input over training rows (standardized inputs are linear in these, except D2p)
def f(xq, linP3, linP1, fz):
    t = H["c"] * kernel_matrix(xq[None], jnp.asarray(X), jnp.asarray(H["ell"]), 1.0, H["kern"], xp=jnp)[0] @ W
    p = t * osd + om; p = p.at[0].set(-jnp.exp(p[0])).at[4].set(jnp.exp(p[4]))
    return jnp.log(model_one(gj, p, linP3, linP1, fz, xp=jnp)[1])[ik]
J = jax.jit(jax.vmap(jax.jacfwd(f)))
rows = np.flatnonzero(train & (resc == 0) & (sims != "mpg_central"))
D = np.asarray(J(*(jnp.asarray(a[rows]) for a in (x, C["linP3"], C["linP1"], C["fz"]))))   # (n, 3 k, 6 inputs), per standardized unit
IN = ["D2p", "n_p", "mF", "sigT", "gamma", "kF"]
print("d ln P1D / d(input, 1 training std): median [16th, 84th pct] over training snapshots; fraction positive")
for a, n in enumerate(IN):
    print(f"  {n:6s} " + "  ".join(f"k={kk}: {np.median(D[:, c, a]):+.3f} [{np.percentile(D[:, c, a], 16):+.3f},{np.percentile(D[:, c, a], 84):+.3f}] pos {np.mean(D[:, c, a] > 0):.2f}" for c, kk in enumerate((1, 3, 5))))
print("kF derivative at k=5 by redshift (median, fraction positive):")
for zz in sorted(set(z[rows])):
    s = np.isclose(z[rows], zz); print(f"  z={zz:.2f}: {np.median(D[s, 2, 5]):+.3f}  pos {np.mean(D[s, 2, 5] > 0):.2f}")
kF = ph["P"][rows, 5]; print(f"expected from exp(-(k/kF)^2) at k=5, kF~10: d ln P/d kF = 2 k^2/kF^3 = {2*25/10**3:.3f} per Mpc^-1 -> x std(kF)={np.std(ph['P'][train,5]):.2f}: {2*25/10**3*np.std(ph['P'][train,5]):+.3f} per std (3D, before projection)")
