"""Posterior shift of each parameter from the truth, and regression of the
cosmology blobs on the square (A = s^2) amplitudes of an emcee chain.

Usage: python amplitude_regression.py <chain_dir> [n_first_steps]
Without n_first_steps, uses the second half of the chain. The intercept of
the regression is the prediction at zero amplitudes; the "mean shift from
amplitudes" is the part of the posterior shift explained by them.
"""
import sys, numpy as np, emcee
d = sys.argv[1]; first = int(sys.argv[2]) if len(sys.argv) > 2 else None
r = np.load(d+"/sampler_results.npy", allow_pickle=True).item()
names = r["parameter_names"]; bnd = r["parameter_bounds"]; ot = r["parameter_otypes"]; tr = r["truth"]
b = emcee.backends.HDFBackend(d+"/emcee_chain.h5", read_only=True)
ch = b.get_chain(); bl = b.get_blobs(); n = ch.shape[0]
s = slice(n//2, n) if first is None else slice(0, first)
print("raw chain range", ch.min().round(3), ch.max().round(3), "window", s)
x = ch[s].reshape(-1, ch.shape[2]); bb = bl[s].reshape(-1, 2)
lo = np.array([bnd[k][0] for k in names]); hi = np.array([bnd[k][1] for k in names])
unit = (ch.min() >= -1e-9) and (ch.max() <= 1+1e-9)
p = lo + x*(hi-lo) if unit else x
print("blob names", r["blob_names"])
print(f"{'param':18s} {'truth':>9s} {'median':>9s} {'std':>8s} {'pull':>6s}")
for i,k in enumerate(names):
    t = tr.get(k, np.nan); t = float(np.ravel(t)[0]) if t is not None else np.nan
    m = np.median(p[:,i]); sd = p[:,i].std()
    print(f"{k:18s} {t:9.4f} {m:9.4f} {sd:8.4f} {(m-t)/sd:6.2f}")
for j,k in enumerate(r["blob_names"]):
    t = float(np.ravel(tr[k])[0]); m = np.median(bb[:,j]); sd = bb[:,j].std()
    print(f"{k:18s} {t:9.4f} {m:9.4f} {sd:8.4f} {(m-t)/sd:6.2f}")
amp = [i for i,k in enumerate(names) if ot.get(k) == "square"]
A = p[:, amp]**2
X = np.column_stack([np.ones(len(A)), A])
for j,k in enumerate(r["blob_names"]):
    coef, *_ = np.linalg.lstsq(X, bb[:,j], rcond=None)
    t = float(np.ravel(tr[k])[0]); sd = bb[:,j].std()
    print(f"{k}: regression intercept at A=0: {coef[0]:.4f} (truth {t:.4f}, pull {(coef[0]-t)/sd:+.2f}); mean shift from amplitudes {np.mean(X[:,1:]@coef[1:])/sd:+.2f} sigma")
coef, *_ = np.linalg.lstsq(X, bb[:,1], rcond=None); sd = bb[:,1].std()
contrib = (A.mean(0)*coef[1:])/sd
for ii,i in enumerate(amp): print(f"  {names[i]:18s} <A>={A[:,ii].mean():.4f}  dn*/dA={coef[1+ii]:+.4f}  shift {contrib[ii]:+.2f} sigma")
g = lambda pre: sum(c for c,i in zip(contrib,amp) if names[i].startswith(pre))
print("HCD total %+.2f sigma, metals total %+.2f sigma" % (g("HCD"), g("f_")))
print("R^2 of n* on amplitudes:", 1 - np.var(bb[:,1]-X@coef)/np.var(bb[:,1]))
