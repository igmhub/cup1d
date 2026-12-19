"""Fix the low-z kF derivative of the best GP (shared Matern-5/2, P1D-LOO hyperparameters) with synthetic points.

1. GP Jacobian of the 8 coefficients w.r.t. the (standardized) kF input at every training row (base GP loop_2.5).
2. Target derivative d(z): per coefficient, the median GP derivative at z >= 3.25, where it is well determined (positive
   d lnP1D/dkF at k=5 as expected), extended to low z either linearly in z ("lin") or as a constant ("const").
3. For every training row with z <= ZMAX: two synthetic points at kF +- DELTA (standardized) with coefficients
   y +- DELTA d(z), extra nugget ETA; they belong to the row's simulation (removed with it in leave-one-out).
4. Hyperparameters again by the leave-one-out ln P1D error of the REAL rows only; evaluation as in study.py.
python aug.py <lin|const> <ETA> [DELTA=0.5] [ZMAX=3.0]  -> res_aug_<mode>_<ETA>.npz
"""
import sys, time, dataclasses, numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
import jax, jax.numpy as jnp, jax.scipy.linalg as jsl
jax.config.update("jax_enable_x64", True)
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, group_index, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch, model_one, _as_dict
MODE, ETA = sys.argv[1], float(sys.argv[2]); DELTA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
ZMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0; TAG = f"aug_{MODE}_{ETA:g}" + ("" if DELTA == 0.5 else f"_d{DELTA:g}") + ("" if ZMAX == 3.0 else f"_z{ZMAX:g}")
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; T0 = time.time(); KF = 5
log = lambda *a: print(f"[{TAG} {time.time()-T0:5.0f}s]", *a, flush=True)
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True))
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
mk = lambda p: SnapshotBatch(**{f.name: C[p + f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C[p + "fz"]))
b, rb = mk(""), mk("r_")
x, y, sims, train = C["x"], C["y_joint"], C["sims"], C["train"]
z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]])
om, osd = C["om"], C["osd"]
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
H0 = np.load(f"{G2}/res_loop_2.5.npz", allow_pickle=True)["hyper"].item(); KERN = H0["kern"]
k1 = geo.k1d; kj = k1[C["ksel"]]; i5 = int(np.argmin(abs(kj - 5.0)))

# ---- 1-2. GP coefficient Jacobian w.r.t. kF and the target derivative
X0, Y0 = x[train], y[train]
W0 = jnp.asarray(cho_solve(cho_factor(kernel_matrix(X0, X0, H0["ell"], 1.0, KERN) + (H0["alpha"] + JITTER) * np.eye(len(X0)), lower=True), Y0))
gpf = lambda xq, X, W, ell: kernel_matrix(xq[None], X, ell, 1.0, KERN, xp=jnp)[0] @ W
dcoef = np.asarray(jax.jit(jax.vmap(lambda xq: jax.jacfwd(lambda u: gpf(u, jnp.asarray(X0), W0, jnp.asarray(H0["ell"])))(xq)[:, KF]))(jnp.asarray(X0)))  # (n_train, 8)
zt = z[train]; zs = sorted(set(zt)); med = np.array([np.median(dcoef[np.isclose(zt, zz)], 0) for zz in zs])   # (n_z, 8)
hi = np.array(zs) >= 3.25
if MODE == "lin":
    A = np.polyfit(np.array(zs)[hi], med[hi], 1); target = lambda zz: np.outer(np.atleast_1d(zz), A[0]) + A[1]
else:
    cst = med[hi].mean(0); target = lambda zz: np.tile(cst, (len(np.atleast_1d(zz)), 1))
Jt = C["J"][train]                                       # d lnP1D(k in [1,5.5]) / d coefficients
print("d lnP1D/dkF at k=5 (per std), median per z:   z: " + " ".join(f"{zz:5.2f}" for zz in zs))
print("   base GP                                     " + " ".join(f"{np.median(Jt[np.isclose(zt, zz), i5] @ dcoef[np.isclose(zt, zz)].T if False else (Jt[np.isclose(zt, zz), i5, :] * dcoef[np.isclose(zt, zz)]).sum(1)):+5.3f}" for zz in zs))
print("   target                                      " + " ".join(f"{np.median((Jt[np.isclose(zt, zz), i5, :] * target(zz)).sum(1)):+5.3f}" for zz in zs))

# ---- 3. synthetic points
src = np.flatnonzero(train & (z <= ZMAX + 1e-9))
xs, ys, gs = [], [], []
for sgn in (+1, -1):
    xx = x[src].copy(); xx[:, KF] += sgn * DELTA; xs.append(xx); ys.append(y[src] + sgn * DELTA * target(z[src])); gs.append(sims[src])
XS, YS, GS = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
XA, YA, GA = np.r_[X0, XS], np.r_[Y0, YS], np.r_[sims[train], GS]; real = np.r_[np.ones(len(X0), bool), np.zeros(len(XS), bool)]
n = len(XA); log(f"{len(X0)} real + {len(XS)} synthetic points (z <= {ZMAX}, delta {DELTA}, eta {ETA:g}, derivative {MODE})")

# ---- 4. hyperparameters by leave-one-out ln P1D error of the real rows (synthetic rows leave with their simulation)
idx, msk = (jnp.asarray(a) for a in group_index(GA))
xj, yj, rj, Jj = jnp.asarray(XA), jnp.asarray(YA), jnp.asarray(real), jnp.asarray(Jt)
def loss(t):
    K = kernel_matrix(xj, xj, jnp.exp(t[:6]), 1.0, KERN, xp=jnp) + jnp.diag(jnp.exp(t[6]) + JITTER + jnp.where(rj, 0.0, ETA))
    L = jnp.linalg.cholesky(K); Kinv = jsl.cho_solve((L, True), jnp.eye(n)); Aa = Kinv @ yj
    def one(ii, m):
        B = jnp.where(m[:, None] & m[None, :], Kinv[ii][:, ii], jnp.eye(len(ii)))
        return jnp.where(m[:, None], jnp.linalg.solve(B, jnp.where(m[:, None], Aa[ii], 0.0)), 0.0)
    E = jnp.zeros_like(yj).at[idx.reshape(-1)].add(jax.vmap(one)(idx, msk).reshape(-1, 8) * msk.reshape(-1, 1))
    return jnp.mean(jnp.einsum("nka,na->nk", Jj, E[:len(X0)]) ** 2)
vg = jax.jit(jax.value_and_grad(loss)); t0 = np.r_[np.log(H0["ell"]), np.log(H0["alpha"])]
log(f"start loss {float(vg(jnp.asarray(t0))[0]):.6g} (base GP, no synthetic points: 0.0001519)")
r = minimize(lambda t: tuple(np.asarray(v, float) for v in vg(jnp.asarray(t))), t0, jac=True, method="L-BFGS-B",
             bounds=[(np.log(1e-2), np.log(1e3))] * 6 + [(np.log(1e-7), 0.0)], options=dict(maxiter=300))
H = dict(c=1.0, ell=np.exp(r.x[:6]), alpha=float(np.exp(r.x[6])), kern=KERN); log(f"loss {r.fun:.6g}; ell {np.round(H['ell'], 1)} alpha {H['alpha']:.2e}")

# ---- evaluation (as study.py) + kF derivative after the fix
def fit_predict(keep, Xq):
    K = kernel_matrix(XA[keep], XA[keep], H["ell"], 1.0, KERN) + np.diag(H["alpha"] + JITTER + np.where(real[keep], 0.0, ETA))
    w = cho_solve(cho_factor(K, lower=True), YA[keep]); return kernel_matrix(Xq, XA[keep], H["ell"], 1.0, KERN) @ w
groups = sorted({s for s in sims[train] if s[4:].isdigit()}, key=lambda s: int(s[4:]))
ev = np.isin(sims, groups) & (resc == 0); P = y.copy(); allA = np.ones(n, bool)
for g in groups:
    held = ev & (sims == g); P[held] = fit_predict(GA != g, x[held])
sd = sims == "mpg_seed"; i0 = train & (resc == 0); rows = np.flatnonzero(sd | i0)
P2 = y.copy(); P2[sd | i0] = fit_predict(allA, x[sd | i0]); PR = fit_predict(allA, C["rx"])
_, m_l1o = predict_batch(geo, b.select(np.flatnonzero(ev)), phys(P[ev])); _, m_full = predict_batch(geo, b.select(rows), phys(P2[sd | i0]))
_, m_reio = predict_batch(geo, rb, phys(PR)); fit1 = C["fit1"]
WA = jnp.asarray(cho_solve(cho_factor(kernel_matrix(XA, XA, H["ell"], 1.0, KERN) + np.diag(H["alpha"] + JITTER + np.where(real, 0.0, ETA)), lower=True), YA))
dnew = np.asarray(jax.jit(jax.vmap(lambda xq: jax.jacfwd(lambda u: gpf(u, xj, WA, jnp.asarray(H["ell"])))(xq)[:, KF]))(jnp.asarray(X0)))
print("   after fix                                   " + " ".join(f"{np.median((Jt[np.isclose(zt, zz), i5, :] * dnew[np.isclose(zt, zz)]).sum(1)):+5.3f}" for zz in zs))
np.savez(f"{G2}/res_{TAG}.npz", l1o=m_l1o / fit1[ev] - 1, l1o_z=z[ev], l1o_sims=sims[ev], seed=m_full[sd[rows]] / fit1[sd] - 1, seed_z=z[sd],
         inset=m_full[i0[rows]] / fit1[i0] - 1, inset_z=z[i0], reio=m_reio / C["rfit"] - 1, reio_z=C["reio_z"], k=geo.k1d, loss=r.fun,
         hyper=np.array(H, dtype=object), allow_pickle=True)
log("saved")
