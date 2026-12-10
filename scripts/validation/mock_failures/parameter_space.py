"""Where each MPG hypercube box sits in the training set, against its minimizer shifts (2026-12-10).

Inputs: training_inputs.npz (emulator inputs of every MPG sim and snapshot, from emulator_small_scales.py)
and $SCRATCH/minimizer_lsq/all/summary.json (least-squares minima of rerun_all.sh). For each box and
snapshot (z 2.25-4.25, no tau rescaling): the distance to the nearest OTHER simulation at the same z in
units of the training standard deviation of each input (Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc), and how
many inputs lie in the outer 10% of the training range at that z. Writes a table and a figure to
$SCRATCH/mock_failures/parameter_space/.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = os.environ["SCRATCH"]
OUT = f"{S}/mock_failures/parameter_space"; os.makedirs(OUT, exist_ok=True)
d = np.load(f"{S}/mock_failures/emulator/training_inputs.npz", allow_pickle=True)
P = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]
lab = np.asarray(d["sim_label"]).astype(str); z = np.asarray(d["z"], float)
keep = (np.isclose(np.asarray(d["val_scaling"], float), 1.0)) & (z > 2.1) & (z < 4.3)
X = np.stack([np.asarray(d[p], float) for p in P], axis=1)[keep]; lab = lab[keep]; z = z[keep]
summ = json.load(open(f"{S}/minimizer_lsq/all/summary.json"))
hyper = [f"mpg_{i}" for i in range(30)]
rows = []
for box in hyper + ["mpg_central", "mpg_seed"]:
    dist, edge = [], []
    for zz in np.unique(z):
        at = np.isclose(z, zz); train = at & np.isin(lab, hyper + ["mpg_central"]); me = at & (lab == box)
        if not me.any():
            continue
        others = train & (lab != box)
        sd = X[train].std(axis=0)
        x = X[me][0]
        dist.append(np.min(np.sqrt((((X[others] - x) / sd) ** 2).sum(axis=1))))
        lo, hi = X[train].min(axis=0), X[train].max(axis=0)
        frac = (x - lo) / (hi - lo)
        edge.append(int(np.sum((frac < 0.1) | (frac > 0.9))))
    runs = summ.get(box, {})
    ok = [v for v in runs.values() if v.get("chi2") is not None and v.get("dD") is not None]
    best = min(ok, key=lambda v: v["chi2"]) if ok else {}
    spread = max(abs(a["dD"] - b["dD"]) for a in ok for b in ok) if len(ok) > 1 else np.nan
    rows.append((box, np.mean(dist), np.max(dist), np.mean(edge), best.get("dD", np.nan), best.get("dn", np.nan), spread))
print(f"{'box':12s} {'mean NN dist':>12s} {'max NN':>7s} {'edge inputs':>11s} {'dD best':>8s} {'dn best':>8s} {'dD spread':>9s}")
for r in rows:
    print(f"{r[0]:12s} {r[1]:12.2f} {r[2]:7.2f} {r[3]:11.2f} {r[4]:+8.2f} {r[5]:+8.2f} {r[6]:9.2f}")
A = np.array([r[1:] for r in rows if r[0] in hyper])
from scipy.stats import spearmanr
for j, name in ((0, "mean NN distance"), (2, "edge inputs")):
    for k, tgt in ((3, "|dD|"), (4, "|dn|"), (5, "dD spread")):
        rho, p = spearmanr(A[:, j], np.abs(A[:, k]), nan_policy="omit")
        print(f"Spearman {name} vs {tgt}: rho {rho:+.2f} (p {p:.2f})")
np.savez(f"{OUT}/parameter_space.npz", rows=np.array(rows, dtype=object))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].scatter(A[:, 0], np.abs(A[:, 3])); ax[0].set_xlabel("mean distance to nearest other sim [training σ]"); ax[0].set_ylabel("|Δ²★ shift| best minimum [σ]")
ax[1].scatter(A[:, 0], A[:, 5]); ax[1].set_xlabel("mean distance to nearest other sim [training σ]"); ax[1].set_ylabel("Δ²★ spread between starts [σ]")
for a in ax:
    for r in rows:
        if r[0] in hyper:
            pass
fig.tight_layout(); fig.savefig(f"{OUT}/distance_vs_shift.png", dpi=110)
print("saved", OUT)
