"""Filtering wavenumber from each simulation's T0(z) (Gnedin & Hui 1998, matter domination):
   k_F^-2(a) = (3/a) int_{a_r}^{a} da' k_J^-2(a') [1 - sqrt(a'/a)],  k_J^-2 = c_s^2 a' / (1.5 Omega_m H0^2),
   c_s^2 = (5/3) k_B T0 / (mu m_p), mu = 0.59; comoving Mpc^-1.
T0 at the snapshots (z = 2-4.5), linear in z between them; above z = 4.5 constant at T0(4.5) up to z_r, zero before.
Writes kfilt.npy: k_F^filt for every cache row and every mpg_reio row, for z_r = 8 and 6."""
import numpy as np
from forestflow.archive.gadget_archive import GadgetArchive3D
C = dict(np.load("/pscratch/sd/j/jjchaves/ff_small_scales/gp2/cache.npz", allow_pickle=True))
a = GadgetArchive3D(average="both")
entries = list(a.training_data) + a.get_testing_data("mpg_central") + a.get_testing_data("mpg_seed") + a.get_testing_data("mpg_reio")
hist, cosmo, kF_meas = {}, {}, {}
for e in entries:
    hist.setdefault(e["sim_label"], {})[float(e["z"])] = float(e["T0"]); cosmo[e["sim_label"]] = e["cosmo_params"]
    kF_meas[(e["sim_label"], float(e["z"]))] = float(e["kF_Mpc"])
print("cosmo_params keys:", sorted(cosmo["mpg_central"].keys()))
KB, MP, MU = 1.380649e-23, 1.67262192e-27, 0.59
def kfilt(sim, z, z_r):
    zs = np.array(sorted(hist[sim])); T = np.array([hist[sim][q] for q in zs])
    cp = cosmo[sim]; H0 = cp["H0"]; om = (cp["omch2"] + cp["ombh2"]) / (H0 / 100) ** 2
    ag = np.linspace(1 / (1 + z_r), 1 / (1 + z), 4000); zg = 1 / ag - 1
    Tg = np.where(zg > zs.max(), T[-1], np.interp(zg, zs, T))
    cs2 = 5 / 3 * KB * Tg / (MU * MP) / 1e6                    # (km/s)^2
    kJm2 = cs2 * ag / (1.5 * om * H0 ** 2)                     # Mpc^2 (comoving)
    af = ag[-1]; lam2 = 3 / af * np.trapezoid(kJm2 * (1 - np.sqrt(ag / af)), ag)
    return 1 / np.sqrt(lam2)
import json
SD = "/global/cfs/projectdirs/desi/users/jjchaves/packages/LaCE/data/sim_suites/Australia20"
ZREI = {f"mpg_{i}": json.load(open(f"{SD}/sim_pair_{i}/parameter.json"))["target_z_rei"] for i in range(30)}
ZREI["mpg_central"] = ZREI["mpg_seed"] = json.load(open(f"{SD}/central/parameter_redundant.json"))["target_z_rei"]
print("z_rei of the training simulations: min %.2f max %.2f; central/seed %.2f" % (min(ZREI.values()), max(ZREI.values()), ZREI["mpg_central"]))
labels = C["labels"]; out = {}
for zr_reio in (6.5, 7.8, 9.0):   # mpg_reio: Puchwein+19 UV background, no z_rei parameter
    out[f"rows_zrei"] = np.array([kfilt(l[0], float(l[1]), ZREI[l[0]]) for l in labels])
    out[f"reio_zrei{zr_reio:g}"] = np.array([kfilt("mpg_reio", float(q), zr_reio) for q in C["reio_z"]])
for zr in (8.0, 6.0):
    out[f"rows_zr{zr:g}"] = np.array([kfilt(l[0], float(l[1]), zr) for l in labels])
    out[f"reio_zr{zr:g}"] = np.array([kfilt("mpg_reio", float(q), zr) for q in C["reio_z"]])
for zr in (8.0, 6.0):   # fixed-z_r versions (kept for reproducibility)
    out[f"rows_zr{zr:g}"] = np.array([kfilt(l[0], float(l[1]), zr) for l in labels]); out[f"reio_zr{zr:g}"] = np.array([kfilt("mpg_reio", float(q), zr) for q in C["reio_z"]])
out["rows_meas"] = np.array([kF_meas[(l[0], float(l[1]))] for l in labels]); out["reio_meas"] = np.array([kF_meas[("mpg_reio", float(q))] for q in C["reio_z"]])
np.save("/pscratch/sd/j/jjchaves/ff_small_scales/reio/kfilt.npy", out, allow_pickle=True)
tr = C["train"]; z = np.array([float(l[1]) for l in labels])
for zr in ("ei",):
    kf = out["rows_zrei"]
    print(f"z_r=z_rei per sim: corr(measured kF, filtering kF) over training rows {np.corrcoef(out['rows_meas'][tr], kf[tr])[0,1]:+.2f}; per z:",
          " ".join(f"{q:.2f}:{np.corrcoef(out['rows_meas'][tr & np.isclose(z, q)], kf[tr & np.isclose(z, q)])[0,1]:+.2f}" for q in sorted(set(z))))
    print(f"    median filtering kF per z: " + " ".join(f"{np.median(kf[tr & np.isclose(z, q)]):.1f}" for q in sorted(set(z))) + "   measured: " + " ".join(f"{np.median(out['rows_meas'][tr & np.isclose(z, q)]):.1f}" for q in sorted(set(z))))
    print(f"    mpg_reio filtering (z_r 7.8): " + " ".join(f"{v:.1f}" for v in out['reio_zrei7.8'][np.argsort(C['reio_z'])]) + "  measured: " + " ".join(f"{v:.1f}" for v in out['reio_meas'][np.argsort(C['reio_z'])]))
