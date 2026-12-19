"""GP option study (all rescalings in training). python study.py <config>; writes res_<config>.npz.

Configs
  cur_fixp3d          current forest_mpg_gp kernel and targets (reference, no retraining)
  cur_joint           current kernel hyperparameters on the joint-fit targets (no retraining)
  ml_<nu>_<alpha>     current architecture (shared ARD Matern-nu kernel for the 8 outputs, zero mean on the standardized
                      targets, fixed nugget alpha), amplitude and length scales by marginal likelihood (as sklearn)
  looc_<nu>           same architecture, length scales and nugget/amplitude ratio by grouped leave-one-simulation-out
                      error on the standardized coefficients
  loop_<nu>           same, by grouped leave-one-out error on ln P1D (k 1-5.5), linearized with the exact Jacobian
  A                   per-output Matern-3/2, linear GLS mean, hyperparameters by per-output coefficient LOO (reference)
  Ap                  same model, all 64 hyperparameters together by the leave-one-out ln P1D error, started at A
Evaluation: exact leave-one-simulation-out refit with fixed hyperparameters (held-out sim removed with all its
rescalings, evaluated at its original mean flux), full-data mpg_seed and mpg_reio, in-set; P1D vs the baseline fit.
"""
import sys, time, dataclasses, numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
import jax, jax.numpy as jnp, jax.scipy.linalg as jsl
jax.config.update("jax_enable_x64", True)
from forestflow.emulator.arinyo_gp_jax import kernel_matrix, covariance, posterior, _design, group_index, _gls, JITTER
from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch, predict_batch
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"; G1 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp"
cfg = sys.argv[1]; T0 = time.time(); TLIM = float(sys.argv[2]) if len(sys.argv) > 2 else 900.0
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True))
geo = FitGeometry(**{f.name: (tuple(C["g_" + f.name]) if f.name == "p3d_shape" else C["g_" + f.name]) for f in dataclasses.fields(FitGeometry)})
mk = lambda p: SnapshotBatch(**{f.name: C[p + f.name] for f in dataclasses.fields(SnapshotBatch) if f.name != "labels"}, labels=[None] * len(C[p + "fz"]))
b, rb = mk(""), mk("r_")
x, sims, train, labels = C["x"], C["sims"], C["train"], C["labels"]
resc = np.array([int(l[2]) for l in labels]); z = np.array([float(l[1]) for l in labels])
y = C["y_fixp3d"] if cfg == "cur_fixp3d" else C["y_joint"]
om, osd = C["om"], C["osd"]
def phys(t):
    p = t * osd + om; p[:, 0] = -np.exp(p[:, 0]); p[:, 4] = np.exp(p[:, 4]); return p
KN = {"0.5": "matern12", "1.5": "matern32", "2.5": "matern52"}
CUR = dict(c=2.06**2, ell=np.array([5.08, 25.8, 0.235, 5.21, 10.3, 2.49]), alpha=1e-4, kern="matern52")
import os
if os.environ.get("SIGEFF"):   # replace the sigT input by sig_eff = sigT (1+d_c)^((gamma-1)/2), 1+d_c = (A/tau_eff)^(1/beta)
    A = float(os.environ["SIGEFF"]); ph = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", allow_pickle=True).item()
    def seff(Q):
        te = -np.log(Q[:, 2]); g = Q[:, 4]; return Q[:, 3] * ((A / te) ** (1 / (2 - 0.7 * (g - 1)))) ** ((g - 1) / 2)
    se, rse = seff(ph["P"]), seff(ph["RP"]); m0, s0 = se[train].mean(), se[train].std()
    x = x.copy(); x[:, 3] = (se - m0) / s0; C["rx"] = C["rx"].copy(); C["rx"][:, 3] = (rse - m0) / s0
    print("using sig_eff input, A =", A)
if os.environ.get("SIGT2"):   # replace the sigT input by sigT^2 (thermal cutoff ln P ~ -k^2 sigT^2 is linear in it)
    ph = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", allow_pickle=True).item()
    q, rq = ph["P"][:, 3] ** 2, ph["RP"][:, 3] ** 2; m0, s0 = q[train].mean(), q[train].std()
    x = x.copy(); x[:, 3] = (q - m0) / s0; C["rx"] = C["rx"].copy(); C["rx"][:, 3] = (rq - m0) / s0
    print("using sigT^2 input")
KEEP = list(range(6))
if os.environ.get("DROP"):   # drop inputs by index (0 D2p, 1 n_p, 2 mF, 3 sigT, 4 gamma, 5 kF)
    KEEP = [a for a in range(6) if str(a) not in os.environ["DROP"].split(",")]
    x = x[:, KEEP]; C["rx"] = C["rx"][:, KEEP]; CUR["ell"] = CUR["ell"][KEEP]; print("keeping inputs", KEEP)
if os.environ.get("KFILT"):   # filtering wavenumber from T0(z) (Gnedin & Hui): "replace" kF or "add" as 7th input
    kf = np.load(os.environ.get("KFILT_FILE", "/pscratch/sd/j/jjchaves/ff_small_scales/reio/kfilt.npy"), allow_pickle=True).item(); zr = os.environ.get("KFILT_ZR", "8")
    if zr.startswith("conv_"):   # conv_<const|linex|trei>: each simulation's z_rei; mpg_reio at z_rei = KFILT_REIO (default 9)
        kc = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/kfilt_conv.npy", allow_pickle=True).item(); cv = zr[5:]
        ir = int(np.argmin(abs(kc["reio_grid"] - float(os.environ.get("KFILT_REIO", "9")))))
        q, rq = np.log(kc[f"rows_{cv}"]), np.log(kc[f"reio_{cv}"][ir])
    else:
        q, rq = (np.log(kf["rows_zrei"]), np.log(kf[f"reio_zrei{zr[2:]}"])) if zr.startswith("ei") else (np.log(kf[f"rows_zr{zr}"]), np.log(kf[f"reio_zr{zr}"]))
    m0, s0 = q[train].mean(), q[train].std()
    if os.environ["KFILT"] == "replace":
        x = x.copy(); x[:, -1] = (q - m0) / s0; C["rx"] = C["rx"].copy(); C["rx"][:, -1] = (rq - m0) / s0
    else:
        x = np.column_stack([x, (q - m0) / s0]); C["rx"] = np.column_stack([C["rx"], (rq - m0) / s0]); CUR["ell"] = np.r_[CUR["ell"], 10.0]
    print("filtering kF:", os.environ["KFILT"], "z_r", zr)
ND = x.shape[1]
xt, yt = x[train], y[train]; Jt = jnp.asarray(C["J"][train]); idx, msk = group_index(sims[train])
idx, msk = jnp.asarray(idx), jnp.asarray(msk); xj, yj = jnp.asarray(xt), jnp.asarray(yt); n = len(xt)
log = lambda *a: print(f"[{cfg} {time.time()-T0:5.0f}s]", *a, flush=True)

def loo_resid(K, R):
    """Grouped LOO residuals of R (n, m) for covariance K, fixed mean: B_g^-1 [K^-1 R]_g; padded rows zero."""
    L = jnp.linalg.cholesky(K); Kinv = jsl.cho_solve((L, True), jnp.eye(K.shape[0])); A = Kinv @ R
    def one(ii, m):
        B = jnp.where(m[:, None] & m[None, :], Kinv[ii][:, ii], jnp.eye(len(ii)))
        return jnp.where(m[:, None], jnp.linalg.solve(B, jnp.where(m[:, None], A[ii], 0.0)), 0.0)
    E = jax.vmap(one)(idx, msk)                                  # (groups, gmax, m)
    return jnp.zeros_like(R).at[idx.reshape(-1)].add(E.reshape(-1, R.shape[1]) * msk.reshape(-1, 1))
P3DW = float(os.environ.get("P3DW", "0"))   # weight of the leave-one-out ln P3D error (cells in the fit mask) in the objective
C3 = dict(np.load(f"{G2}/cache_p3d.npz")); M3 = C3["mask3"]
if P3DW > 0:
    J3t = jnp.asarray(np.where(M3[train][..., None], np.nan_to_num(C3["J3"][train]), 0.0)); n3 = jnp.asarray(M3[train].sum(1))
def p1d_loss(E):
    l = jnp.mean(jnp.einsum("nka,na->nk", Jt, E) ** 2)
    if P3DW > 0:
        l = l + P3DW * jnp.mean(jnp.sum(jnp.einsum("nca,na->nc", J3t, E) ** 2, 1) / n3)
    return l

def optimize(fun, t0, bounds):
    vg = jax.jit(jax.value_and_grad(fun)); best = [np.inf, np.asarray(t0)]
    class Out(Exception): pass
    def f(t):
        if time.time() - T0 > TLIM: raise Out
        v, g = vg(jnp.asarray(t)); v = float(v)
        if v < best[0]: best[:] = [v, np.array(t)]
        return v, np.asarray(g)
    try:
        r = minimize(f, t0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=400)); log("optimizer:", r.message)
    except Out:
        log("time limit reached, using best point so far")
    log(f"loss {best[0]:.6g}"); return best[1], best[0]

# ---------------------------------------------------------------- hyperparameters
shared = not cfg.startswith("A")
if cfg in ("cur_fixp3d", "cur_joint"):
    H = dict(CUR); loss = np.nan
elif cfg.startswith("ml_"):
    _, nu, al = cfg.split("_"); al = float(al); kern = KN[nu]
    def nlml(t):
        K = jnp.exp(t[0]) * kernel_matrix(xj, xj, jnp.exp(t[1:]), 1.0, kern, xp=jnp) + (al + JITTER) * jnp.eye(n)
        L = jnp.linalg.cholesky(K); a = jsl.cho_solve((L, True), yj)
        return 0.5 * jnp.sum(yj * a) + yj.shape[1] * jnp.sum(jnp.log(jnp.diag(L)))
    t, loss = optimize(nlml, np.r_[np.log(CUR["c"]), np.log(CUR["ell"])], [(np.log(1e-3), np.log(1e4))] + [(np.log(1e-2), np.log(1e3))] * 6)
    H = dict(c=float(np.exp(t[0])), ell=np.exp(t[1:]), alpha=al, kern=kern)
elif cfg.startswith(("looc_", "loop_", "loopb_")):
    kern = KN[cfg.split("_")[1]]; p1d = cfg.startswith("loop"); blin = cfg.startswith("loopb")
    def f(t):
        K = kernel_matrix(xj, xj, jnp.exp(t[:ND]), 1.0, kern, xp=jnp) + (jnp.exp(t[ND]) + JITTER) * jnp.eye(n)
        if blin:   # Bayesian linear trend: + sum_i v_i x_i x'_i, variances v_i chosen by the same objective
            K = K + (xj * jnp.exp(t[7:13])) @ xj.T
        E = loo_resid(K, yj)
        return p1d_loss(E) if p1d else jnp.mean(E ** 2)
    t0 = np.r_[np.log(CUR["ell"]), np.log(CUR["alpha"] / CUR["c"])]; bnd = [(np.log(1e-2), np.log(1e3))] * ND + [(np.log(1e-7), np.log(1.0))]
    if blin:   # start at the loop_<nu> optimum with a small linear term
        hb = np.load(f"{G2}/res_loop_{cfg.split('_')[1]}.npz", allow_pickle=True)["hyper"].item()
        t0 = np.r_[np.log(hb["ell"]), np.log(hb["alpha"]), np.full(6, np.log(float(__import__("os").environ.get("LV0", "1e-3"))))]; bnd += [(np.log(1e-8), np.log(1e2))] * 6
    t, loss = optimize(f, t0, bnd)
    H = dict(c=1.0, ell=np.exp(t[:ND]), alpha=float(np.exp(t[ND])), kern=kern, linear_var=np.exp(t[7:13]) if blin else None)
else:
    hs = [dict(np.load(f"{G1}/hyper_joint_matern32_loo_floor0.001_{a}.npz")) for a in range(8)]
    T = np.array([np.r_[0.5 * np.log(float(h["amplitude2"])), np.log(h["length_scale"]), 0.5 * np.log(float(h["noise2"]))] for h in hs])
    loss = np.nan
    if cfg == "Ap":
        def f(tt):
            tt = tt.reshape(8, 8); cols = []
            for a in range(8):
                K = covariance(xj, xj, jnp.exp(tt[a, 1:7]), jnp.exp(2 * tt[a, 0]), "matern32", None, xp=jnp) + (jnp.exp(2 * tt[a, 7]) + JITTER) * jnp.eye(n)
                _, r = _gls(K, xj, yj[:, a], jnp, "linear")      # full-data GLS mean, as in the per-output LOO objective
                cols.append(loo_resid(K, r[:, None])[:, 0])
            return p1d_loss(jnp.stack(cols, 1))
        bnd = ([(-5, 5)] + [(np.log(0.05), np.log(1e3))] * 6 + [(np.log(1e-3), 0.0)]) * 8
        log(f"start loss {float(jax.jit(f)(jnp.asarray(T.reshape(-1)))):.6g}")
        t, loss = optimize(f, T.reshape(-1), bnd); T = t.reshape(8, 8)
    H = dict(T=T)

# ---------------------------------------------------------------- predictions
def fit_predict(keep, Xq):
    """Prediction at Xq from rows `keep` with fixed hyperparameters."""
    if shared:
        lv = H.get("linear_var")
        K = H["c"] * covariance(x[keep], x[keep], H["ell"], 1.0, H["kern"], lv) + (H["alpha"] + JITTER) * np.eye(keep.sum())
        w = cho_solve(cho_factor(K, lower=True), y[keep])
        return H["c"] * covariance(Xq, x[keep], H["ell"], 1.0, H["kern"], lv) @ w
    out = np.zeros((len(Xq), 8))
    for a, t in enumerate(H["T"]):
        s2, ell, n2 = np.exp(2 * t[0]), np.exp(t[1:7]), np.exp(2 * t[7])
        beta, w = posterior(x[keep], y[keep, a], s2, ell, n2, mean="linear", kernel="matern32")
        out[:, a] = _design(Xq, np, "linear") @ beta + kernel_matrix(Xq, x[keep], ell, s2, "matern32") @ w
    return out
groups = sorted({s for s in sims[train] if s[4:].isdigit()}, key=lambda s: int(s[4:]))
ev = np.isin(sims, groups) & (resc == 0); P = y.copy()
for g in groups:
    held = ev & (sims == g); P[held] = fit_predict(train & (sims != g), x[held])
sd = sims == "mpg_seed"; i0 = train & (resc == 0)
Pfull = fit_predict(train, x[sd | i0]); PR = fit_predict(train, C["rx"])
P2 = y.copy(); P2[sd | i0] = Pfull
c_l1o, m_l1o = predict_batch(geo, b.select(np.flatnonzero(ev)), phys(P[ev]))
c_full, m_full = predict_batch(geo, b.select(np.flatnonzero(sd | i0)), phys(P2[sd | i0]))
r3 = lambda c, sel: np.where(M3[sel], np.asarray(c) / C3["fit3"][sel] - 1, np.nan)
c_reio, m_reio = predict_batch(geo, rb, phys(PR))
RF = dict(np.load("/pscratch/sd/j/jjchaves/ff_small_scales/fits/k3d4.5_k1d6.0_mpg_reio/joint_compare_5543333_1.npz", allow_pickle=True))
reio_p3d = np.where(RF["mask3"].astype(bool), np.asarray(c_reio) / RF["model3_5543333_1"] - 1, np.nan)
fit1 = C["fit1"]; rows = np.flatnonzero(sd | i0)
if cfg == "cur_fixp3d":   # baseline of the comparison is always the joint fit, also for the fixp3d-target GP
    pass
np.savez(f"{G2}/res_{cfg}" + __import__("os").environ.get("TAG", "") + ".npz", l1o=m_l1o / fit1[ev] - 1, l1o_z=z[ev], l1o_sims=sims[ev],
         seed=m_full[sd[rows]] / fit1[sd] - 1, seed_z=z[sd], inset=m_full[i0[rows]] / fit1[i0] - 1, inset_z=z[i0],
         reio=m_reio / C["rfit"] - 1, l1o_p3d=r3(c_l1o, ev), reio_p3d=reio_p3d, mu3c=np.bincount(geo.cell3, geo.mu3 * geo.w3, geo.n_cells) / np.maximum(np.bincount(geo.cell3, geo.w3, geo.n_cells), 1e-30), seed_p3d=r3(np.asarray(c_full)[sd[rows]], sd), k3=np.bincount(geo.cell3, geo.k3 * geo.w3, geo.n_cells) / np.maximum(np.bincount(geo.cell3, geo.w3, geo.n_cells), 1e-30), reio_z=C["reio_z"], k=geo.k1d, loss=loss,
         hyper=np.array(H, dtype=object), allow_pickle=True)
log("saved")
