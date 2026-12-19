"""Effective thermal broadening at the density the forest probes: sig_eff = sigT (1+d_c)^((gamma-1)/2), with the
characteristic absorber density from tau(d_c) = A: tau = tau_eff (1+d)^beta, beta = 2 - 0.7 (gamma-1), tau_eff = -ln mF
-> 1+d_c = (A/tau_eff)^(1/beta). Is mpg_reio inside the training hull when sigT is replaced by sig_eff, and does its
emulator error follow its distance outside the hull? Whole training set (all sims, rescalings, z)."""
import numpy as np
from scipy.optimize import linprog, nnls
G2 = "/pscratch/sd/j/jjchaves/ff_small_scales/gp2"
C = dict(np.load(f"{G2}/cache.npz", allow_pickle=True)); ph = np.load("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", allow_pickle=True).item()
P, RP, train, rz = ph["P"][C["train"]], ph["RP"], C["train"], C["reio_z"]
d = np.load(f"{G2}/res_loop_2.5.npz", allow_pickle=True); k = d["k"]; s = (k >= 3) & (k < 5.5)
err = 100 * np.sqrt(np.mean(d["reio"][:, s] ** 2, 1))
def feats(Q, A, mode):
    D2, n, mF, sT, g, kF = Q.T; te = -np.log(mF); beta = 2 - 0.7 * (g - 1); dc = (A / te) ** (1 / beta)
    se = sT * dc ** ((g - 1) / 2)
    cols = {"sigT": [D2, n, mF, sT, g, kF], "sig_eff (replaces sigT)": [D2, n, mF, se, g, kF],
            "sig_eff, no gamma": [D2, n, mF, se, kF], "sigT, no gamma": [D2, n, mF, sT, kF]}[mode]
    return np.column_stack(cols), se, dc
def hull_dist(X, q):
    """Distance of q to the convex hull of X (standardized), via NNLS with a heavily weighted sum-to-one row."""
    W = 1e3; A = np.r_[X.T, W * np.ones((1, len(X)))]; lam, r = nnls(A, np.r_[q, W], maxiter=20000); return np.linalg.norm(X.T @ lam - q)
order = np.argsort(rz)
for A in (0.5, 1.0, 2.0):
    for mode in ("sigT", "sig_eff (replaces sigT)", "sigT, no gamma", "sig_eff, no gamma"):
        X, se, dc = feats(P, A, mode); Q, rse, rdc = feats(RP, A, mode)
        mu, sd = X.mean(0), X.std(0); Xs, Qs = (X - mu) / sd, (Q - mu) / sd
        dist = np.array([hull_dist(Xs, Qs[i]) for i in order])
        r = np.corrcoef(dist, err[order])[0, 1]
        line = " ".join(f"{v:5.2f}" for v in dist)
        print(f"A={A:3.1f} {mode:24s} hull distance z=2.0..4.5: {line}   corr with error {r:+.2f}")
    X, se, dc = feats(P, A, "sig_eff (replaces sigT)"); Q, rse, rdc = feats(RP, A, "sig_eff (replaces sigT)")
    pos = (rse - se.min()) / (se.max() - se.min())
    print(f"      mpg_reio sig_eff position in whole training range z=2.0..4.5: " + " ".join(f"{v:5.2f}" for v in pos[order]) + "   (1+d_c at z=2,3,4.5: " + " ".join(f"{rdc[order][j]:.2f}" for j in (0, 4, 10)) + ")")
print("mpg_reio emulator error k3-5.5 (%) z=2.0..4.5:  " + " ".join(f"{v:5.1f}" for v in err[order]))
