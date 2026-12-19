"""Filtering wavenumber from T0(z) (Gnedin & Hui) with each simulation's z_rei, for three conventions above z=4.5:
  const: T0 = T0(4.5) up to z_rei;  linex: linear extrapolation in z from the z=4.25, 4.5 snapshots (clipped 3e3-4e4 K);
  trei:  T0 = 2e4 K at z_rei, linear in z down to T0(4.5).  Zero before z_rei.
mpg_reio (Puchwein+19 UVB, no z_rei parameter): grid of effective z_rei 5.5-15. Writes kfilt_conv.npy."""
import json, numpy as np
from forestflow.archive.gadget_archive import GadgetArchive3D
C = dict(np.load("/pscratch/sd/j/jjchaves/ff_small_scales/gp2/cache.npz", allow_pickle=True))
SD = "/global/cfs/projectdirs/desi/users/jjchaves/packages/LaCE/data/sim_suites/Australia20"
ZREI = {f"mpg_{i}": json.load(open(f"{SD}/sim_pair_{i}/parameter.json"))["target_z_rei"] for i in range(30)}
ZREI["mpg_central"] = ZREI["mpg_seed"] = json.load(open(f"{SD}/central/parameter_redundant.json"))["target_z_rei"]
a = GadgetArchive3D(average="both")
hist, cosmo = {}, {}
for e in list(a.training_data) + a.get_testing_data("mpg_central") + a.get_testing_data("mpg_seed") + a.get_testing_data("mpg_reio"):
    hist.setdefault(e["sim_label"], {})[float(e["z"])] = float(e["T0"]); cosmo[e["sim_label"]] = e["cosmo_params"]
KB, MP, MU = 1.380649e-23, 1.67262192e-27, 0.59
def kfilt(sim, z, z_r, conv):
    zs = np.array(sorted(hist[sim])); T = np.array([hist[sim][q] for q in zs]); zmax = zs.max()
    cp = cosmo[sim]; H0 = cp["H0"]; om = (cp["omch2"] + cp["ombh2"]) / (H0 / 100) ** 2
    ag = np.linspace(1 / (1 + max(z_r, zmax)), 1 / (1 + z), 4000); zg = 1 / ag - 1; hi = zg > zmax
    Tg = np.interp(zg, zs, T)
    if conv == "const": Tg[hi] = T[-1]
    elif conv == "linex": Tg[hi] = np.clip(T[-1] + (T[-1] - T[-2]) / (zs[-1] - zs[-2]) * (zg[hi] - zmax), 3e3, 4e4)
    elif conv == "trei": Tg[hi] = T[-1] + (2e4 - T[-1]) * (zg[hi] - zmax) / max(z_r - zmax, 1e-6)
    kJm2 = 5 / 3 * KB * Tg / (MU * MP) / 1e6 * ag / (1.5 * om * H0 ** 2)
    af = ag[-1]; return 1 / np.sqrt(3 / af * np.trapezoid(kJm2 * (1 - np.sqrt(ag / af)), ag))
out = {"reio_grid": np.arange(5.5, 15.01, 0.25)}
for conv in ("const", "linex", "trei"):
    out[f"rows_{conv}"] = np.array([kfilt(l[0], float(l[1]), ZREI[l[0]], conv) for l in C["labels"]])
    out[f"reio_{conv}"] = np.array([[kfilt("mpg_reio", float(q), zr, conv) for q in C["reio_z"]] for zr in out["reio_grid"]])
    print(conv, "median kF_filt per z:", " ".join(f"{np.median(out[f'rows_{conv}'][C['train'] & np.isclose([float(l[1]) for l in C['labels']], q)]):.1f}" for q in (2.0, 3.0, 4.5)))
np.save("/pscratch/sd/j/jjchaves/ff_small_scales/reio/kfilt_conv.npy", out, allow_pickle=True)
