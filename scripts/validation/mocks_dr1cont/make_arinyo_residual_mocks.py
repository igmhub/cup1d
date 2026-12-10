"""P1D files (mock_p1d_file) for the residual-injection test of the MPG in-sample scatter (2026-12-10).

The forest_mpg_gp GP reproduces its training targets (Arinyo best fits, arinyo_fixp3d) to <= 0.06% in
P1D, while the Arinyo fits differ from the simulation P1D by ~3% rms (and +1.8% at k < 1/Mpc in every
box). For an MPG box and each snapshot (central thermal history), with R = P_sim / P_Arinyo-fit
smoothed in ln k (degree-4 polynomial on 0.09 < k < 5/Mpc, constant beyond) and T(z, k) the mean of the
smoothed R over the 30 hypercube boxes:
    full      P_GP(true inputs) * R_s          (= the simulation P1D, smoothed through the Arinyo model)
    common    P_GP(true inputs) * T            (only the part of the Arinyo residual shared by all boxes)
    specific  P_GP(true inputs) * R_s / T      (only the box's own part)
Writes $SCRATCH/arinyo_residual_mocks/<sim>_<kind>.npz (z, k_iMpc, P1D_Mpc) on the archive k grid of
the cup1d MPG mock, and prints the rms of each kind relative to the simulation P1D.
Run with env lace: python make_arinyo_residual_mocks.py mpg_18 mpg_14 mpg_central
"""

import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator import load_emulator
from forestflow.model import ArinyoModel
from lace.cosmo import cosmology

IN = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]
KLO, KHI, DEG = 0.09, 5.0, 4
OUT = os.path.join(os.environ["SCRATCH"], "arinyo_residual_mocks")


def snapshots(arch, sim):
    if sim == "mpg_central":
        return arch.get_testing_data(sim)
    return [e for e in arch.get_training_data(sim) if e["ind_rescaling"] == 0]


def smooth_ratio(k, r):
    """Degree-DEG polynomial in ln k fitted on KLO < k < KHI (uniform in ln k), constant beyond."""
    m = (k > KLO) & (k < KHI) & np.isfinite(r)
    x = np.log(k[m])
    w = np.gradient(x)  # archive grid is linear in k: weight to make the fit uniform in ln k
    c = np.polyfit(x, np.log(r[m]), DEG, w=np.sqrt(w))
    xx = np.clip(np.log(np.maximum(k, 1e-30)), np.log(KLO), np.log(KHI))
    return np.exp(np.polyval(c, xx))


def per_box(arch, emu, sim):
    """{z: (k, P_sim, P_ari, P_gp, R_s)} for one box."""
    snaps = snapshots(arch, sim)
    m = ArinyoModel(cosmology.Cosmology(snaps[0]["cosmo_params"]))
    out = {}
    for e in snaps:
        z = round(float(e["z"]), 3)
        k = np.asarray(e["k_iMpc"], float)
        ok = k > 0
        lin = m.linear.get_linear_theory(z)
        p_sim = np.asarray(e["P1D_Mpc"], float)
        p_ari = np.full_like(k, np.nan)
        p_gp = np.full_like(k, np.nan)
        p_ari[ok] = m.P1D_Mpc(lin, z, k[ok], e["arinyo_fixp3d"])
        p_gp[ok] = m.P1D_Mpc(lin, z, k[ok], emu.evaluate({p: e[p] for p in IN}))
        r_s = np.full_like(k, np.nan)
        r_s[ok] = smooth_ratio(k[ok], p_sim[ok] / p_ari[ok])
        out[z] = (k, p_sim, p_ari, p_gp, r_s)
    return out


def main(sims):
    os.makedirs(OUT, exist_ok=True)
    arch = GadgetArchive3D(postproc="Cabayol23_fixp3d")
    emu = load_emulator()
    # common part of the residual: mean of the smoothed R over the hypercube, per z
    allr = {}
    for i in range(30):
        for z, v in per_box(arch, emu, f"mpg_{i}").items():
            allr.setdefault(z, []).append(np.interp(v[0], v[0], v[4]))
    template = {z: np.nanmean(np.array(v), axis=0) for z, v in allr.items()}
    for sim in sims:
        box = per_box(arch, emu, sim)
        zs = sorted(box)
        k = box[zs[0]][0]
        for kind in ("full", "common", "specific"):
            P = []
            for z in zs:
                kk, p_sim, p_ari, p_gp, r_s = box[z]
                assert np.allclose(kk, k), "snapshots on different k grids"
                T = template[z]
                P.append(p_gp * {"full": r_s, "common": T, "specific": r_s / T}[kind])
            P = np.array(P)
            ok = k > 0
            np.savez(f"{OUT}/{sim}_{kind}.npz", z=np.array(zs), k_iMpc=k[ok], P1D_Mpc=P[:, ok])
            sel = ok & (k < 4)
            d = [100 * np.sqrt(np.nanmean((P[i][sel] / box[z][1][sel] - 1) ** 2)) for i, z in enumerate(zs)]
            print(f"{sim:12s} {kind:9s} rms vs simulation (k < 4/Mpc): {np.mean(d):.2f}%")
        lo = (k > 0) & (k < 1)
        print(f"{sim:12s} R_s at k<1/Mpc: {np.mean([100 * np.nanmean(box[z][4][lo] - 1) for z in zs]):+.2f}%, "
              f"template: {np.mean([100 * np.nanmean(template[z][lo] - 1) for z in zs]):+.2f}%")


if __name__ == "__main__":
    main(sys.argv[1:] or ["mpg_18", "mpg_14", "mpg_central"])
