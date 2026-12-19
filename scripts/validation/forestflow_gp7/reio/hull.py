"""Where is mpg_reio in the emulator input space? Whole training set (30 sims + central, all rescalings, all z),
z is not an input. Per-input range position, 6D and 5D (no mF) convex-hull membership, nearest neighbours, and 2D
projections figure."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import linprog
sys.path.insert(0, "/pscratch/sd/j/jjchaves/ff_small_scales/gp"); import gp_data
from forestflow.plots.style import apply_house_style
C = dict(np.load("/pscratch/sd/j/jjchaves/ff_small_scales/gp2/cache.npz", allow_pickle=True))
D = gp_data.load(); tr = D["transform"]; IN = list(gp_data.INPUTS)
x, rx, train, rz = C["x"], C["rx"], C["train"], C["reio_z"]
z = np.array([float(l[1]) for l in C["labels"]]); resc = np.array([int(l[2]) for l in C["labels"]]); sims = C["sims"]
inv = lambda X: np.column_stack([tr.transf_stand({n: X[:, i] for i, n in enumerate(IN)}, type_stand="input", direct=False)[n] for n in IN])
P, RP = inv(x), inv(rx)
assert np.allclose(P[:, 2], D["phys_in"]["mF"])
def in_hull(pts, q):
    n = len(pts); r = linprog(np.zeros(n), A_eq=np.r_[pts.T, np.ones((1, n))], b_eq=np.r_[q, 1], bounds=(0, None), method="highs")
    return r.status == 0
X = x[train]; X5 = X[:, [0, 1, 3, 4, 5]]
lo, hi = X.min(0), X.max(0)
nn_train = np.median([np.sort(np.sqrt(((X - t) ** 2).sum(1)))[1] for t in X[::7]])
print("inputs:", IN)
print("whole-set training range (physical):", " ".join(f"{n} [{a:.3g},{b:.3g}]" for n, a, b in zip(IN, P[train].min(0), P[train].max(0))))
print(" z   | mpg_reio physical inputs                  | position in whole training range (0-1)        | in hull 6D / 5D(no mF) | NN dist / median NN spacing")
for i in np.argsort(rz):
    pos = (rx[i] - lo) / (hi - lo); dn = np.sqrt(((X - rx[i]) ** 2).sum(1)).min()
    print(f"{rz[i]:.2f} | " + " ".join(f"{v:9.4g}" for v in RP[i]) + " | " + " ".join(f"{v:5.2f}" for v in pos)
          + f" | {str(in_hull(X, rx[i])):5s} / {str(in_hull(X5, rx[i, [0, 1, 3, 4, 5]])):5s} | {dn / nn_train:4.1f}")
np.save("/pscratch/sd/j/jjchaves/ff_small_scales/reio/phys.npy", dict(P=P, RP=RP), allow_pickle=True)
# projections: training resc-0 coloured by z, mF panels with all rescalings in grey
apply_house_style()
pairs = [("sigT_Mpc", "gamma"), ("sigT_Mpc", "kF_Mpc"), ("gamma", "kF_Mpc"), ("Delta2_p", "sigT_Mpc"), ("mF", "sigT_Mpc"), ("Delta2_p", "kF_Mpc")]
fig, axs = plt.subplots(2, 3, figsize=(16, 9.5)); axs = axs.reshape(-1)
t0 = train & (resc == 0)
for ax, (a, b) in zip(axs, pairs):
    ia, ib = IN.index(a), IN.index(b)
    if "mF" in (a, b):
        ax.scatter(P[train, ia], P[train, ib], s=3, c="0.8", label="all rescalings")
    sc = ax.scatter(P[t0, ia], P[t0, ib], s=7, c=z[t0], cmap="viridis", vmin=2, vmax=4.5)
    ax.plot(RP[np.argsort(rz), ia], RP[np.argsort(rz), ib], "-", color="r", lw=1)
    ax.scatter(RP[:, ia], RP[:, ib], s=90, c=rz, cmap="viridis", vmin=2, vmax=4.5, marker="*", edgecolor="r", lw=1.2, zorder=5)
    for j in np.argsort(rz):
        if rz[j] in (2.0, 2.5, 3.0, 3.5, 4.5): ax.annotate(f"{rz[j]:.1f}", (RP[j, ia], RP[j, ib]), color="r", fontsize=10, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(a.replace("_", r"\_"), fontsize=14); ax.set_ylabel(b.replace("_", r"\_"), fontsize=14)
fig.colorbar(sc, ax=axs, label="z", shrink=0.6)
fig.suptitle("Emulator inputs: training simulations (dots, original mean flux; grey: all rescalings) and mpg_reio (red stars)", fontsize=13)
out = "/global/homes/j/jjchaves/claude_figures/reio_input_space.png"; fig.savefig(out, dpi=80, bbox_inches="tight"); print(out)
