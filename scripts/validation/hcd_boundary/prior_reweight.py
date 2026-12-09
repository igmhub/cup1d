"""Importance-reweight a square-amplitude chain (flat in s, p(A) ~ A^-1/2) to
priors p(A) ~ A^-alpha on the HCD amplitudes: weight = prod_i s_i^-(2 alpha - 1)."""
import sys, numpy as np, emcee
d = sys.argv[1]
r = np.load(d+"/sampler_results.npy", allow_pickle=True).item()
names = r["parameter_names"]; bnd = r["parameter_bounds"]; ot = r["parameter_otypes"]; tr = r["truth"]
b = emcee.backends.HDFBackend(d+"/emcee_chain.h5", read_only=True)
ch = b.get_chain(); bl = b.get_blobs(); n = ch.shape[0]
x = ch[n//2:].reshape(-1, ch.shape[2]); bb = bl[n//2:].reshape(-1, 2)
lo = np.array([bnd[k][0] for k in names]); hi = np.array([bnd[k][1] for k in names]); p = lo + x*(hi-lo)
nt = float(np.ravel(tr["n_star"])[0]); dt = float(np.ravel(tr["Delta2_star"])[0]); sd = bb[:,1].std(); sdd = bb[:,0].std()
for group, pre in (("HCD", "HCD_damp"), ("all 14", "")):
    idx = [i for i,k in enumerate(names) if ot.get(k) == "square" and k.startswith(pre)]
    ls = np.log(np.clip(p[:, idx], 1e-12, None)).sum(1)
    print(f"-- prior p(A) ~ A^-alpha on {group} amplitudes")
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        lw = -(2*alpha - 1)*ls; w = np.exp(lw - lw.max()); w /= w.sum()
        ess = 1/np.sum(w**2)
        mn = np.sum(w*bb[:,1]); md = np.sum(w*bb[:,0])
        print(f"  alpha {alpha:4.2f}: n_star {mn:.4f} ({(mn-nt)/sd:+.2f} sigma)  Delta2_star {md:.4f} ({(md-dt)/sdd:+.2f} sigma)  ESS {ess:,.0f} of {len(w):,}")
