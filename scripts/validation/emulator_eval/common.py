"""Shared pieces of the emulator evaluation: snapshot cache, emulator inputs, Arinyo coefficients, P1D projection.

Snapshots: every MPG simulation at its original mean flux (30 hypercube, mpg_central, mpg_seed, mpg_reio), with the
archive inputs, T0, cosmology, the projection arrays of the Arinyo fitter (kmax_3d 4.5, kmax_1d 6) and the P1D of
the joint Arinyo fit (the reference of every accuracy number; see forestflow/emulator/covariance.py for why).
Cached in $SCRATCH/emulator_eval/snapshots.npz (the archive takes ~1 min to load).
"""
import dataclasses
from pathlib import Path

import numpy as np

import forestflow

FF = Path(forestflow.__path__[0]).parent
OUT = Path("/pscratch/sd/j/jjchaves/emulator_eval")
FITS = FF / "data/best_arinyo/joint_k3d4.5_k1d6.0/joint_compare_5543333_1.npz"
FITS_REIO = FF / "data/best_arinyo/joint_k3d4.5_k1d6.0/joint_compare_5543333_1_mpg_reio.npz"
FIT_KEY = "model1_5543333_1"
INPUTS6 = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")
CACHE = OUT / "snapshots.npz"


def snapshots():
    """dict of arrays, one row per snapshot: sim, z, inputs, T0, ombh2/omch2/H0, linP3, linP1, fz, fit; geometry."""
    if CACHE.exists():
        return {k: v for k, v in np.load(CACHE, allow_pickle=True).items()}
    from forestflow.archive.gadget_archive import GadgetArchive3D
    from forestflow.fitting import ArinyoFitter
    from forestflow.fitting.jax_fitter import FitGeometry, SnapshotBatch
    archive = GadgetArchive3D(average="both")
    recs = (list(archive.training_data) + archive.get_testing_data("mpg_central") + archive.get_testing_data("mpg_seed")
            + archive.get_testing_data("mpg_reio"))
    key = lambda s, z, r: (str(s), round(float(z), 3), int(r))
    by = {key(r["sim_label"], r["z"], r["ind_rescaling"]): r for r in recs}
    rows, fit = [], []
    for path in (FITS, FITS_REIO):
        D = dict(np.load(path, allow_pickle=True))
        for i, l in enumerate(D["labels"]):
            if int(l[2]) == 0:
                rows.append(by[key(*l[:3])])
                fit.append(D[FIT_KEY][i])
    fitter = ArinyoFitter(kmax_3d=4.5, kmax_1d=6.0)
    geo = FitGeometry.from_fitter(fitter, rows[0])
    batch = SnapshotBatch.from_snapshots(fitter, geo, rows)
    c = {"sim": np.array([str(r["sim_label"]) for r in rows]), "z": np.array([float(r["z"]) for r in rows]),
         "fit": np.array(fit), "k": np.asarray(geo.k1d)}
    for n in INPUTS6 + ("T0",):
        c[n] = np.array([float(r[n]) for r in rows])
    for n in ("ombh2", "omch2", "H0"):
        c[n] = np.array([float(r["cosmo_params"][n]) for r in rows])
    for n in ("linP3", "linP1", "fz"):
        c[n] = np.asarray(getattr(batch, n))
    c["geometry"] = np.array(dataclasses.asdict(geo), dtype=object)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **c, allow_pickle=True)
    return snapshots()


def z_reion_table():
    from forestflow.emulator.arinyo_gp7 import simulation_z_reion
    return simulation_z_reion()


def filtering_scale(S, idx, emu):
    """kF_filt_Mpc of snapshots ``idx`` from their simulation's T0 snapshots, with the bundle's convention
    (``metadata["filtering"]["z_reion"]``: a number, or "own" for ForestFlow/data/mpg_reionization.csv)."""
    from lace.cosmo.thermal_broadening import thermal_broadening_kms
    from forestflow.emulator import filtering as F
    conv = dict(getattr(emu, "metadata", {}).get("filtering", {}))
    z_conv = conv.get("z_reion", F.Z_REION)
    table = z_reion_table() if z_conv == "own" else None
    out = np.empty(len(idx))
    hist = {}
    for j, i in enumerate(idx):
        sim = S["sim"][i]
        if sim not in hist:
            m = np.flatnonzero(S["sim"] == sim)
            o = m[np.argsort(S["z"][m])]
            hist[sim] = F.snapshot_history(S["z"][o], thermal_broadening_kms(S["T0"][o]))
        zr = table[sim] if table is not None else float(z_conv)
        om = F.omega_m_cb(S["ombh2"][i], S["omch2"][i], S["H0"][i])
        out[j] = F.filtering_wavenumber_from_history(float(S["z"][i]), hist[sim], om, S["H0"][i], F.N_NODES_TRAINING,
                                                     z_reion=zr)[0]
    return out


def inputs_for(S, idx, emu):
    """Physical emulator inputs of snapshots ``idx`` (dict name -> (n,))."""
    inp = {n: S[n][idx] for n in INPUTS6}
    if "kF_filt_Mpc" in emu.input_labels:
        inp["kF_filt_Mpc"] = filtering_scale(S, idx, emu)
    return inp


def arinyo(emu, inputs):
    """Physical Arinyo coefficients (n, 8), ARINYO_PARAMETER_NAMES order."""
    from forestflow.conventions import ARINYO_PARAMETER_NAMES
    names = list(emu.input_labels)
    if hasattr(emu, "predict_physical"):
        return np.asarray(emu.predict_physical(np.column_stack([inputs[n] for n in names])))
    n = len(inputs[names[0]])
    return np.array([[float(np.squeeze(emu.evaluate({m: float(inputs[m][i]) for m in names})[a]))
                      for a in ARINYO_PARAMETER_NAMES] for i in range(n)])


def p1d(S, idx, ari, linear_scale=None):
    """Arinyo P1D (n, n_k) of snapshots ``idx`` with coefficients ``ari``; ``linear_scale`` (n,) multiplies the
    linear power (used for the amplitude part of the Delta2_p derivative)."""
    from forestflow.fitting.jax_fitter import FitGeometry, model_one, _as_dict
    geo = FitGeometry(**S["geometry"].item())
    g = _as_dict(geo, np)
    s = np.ones(len(idx)) if linear_scale is None else linear_scale
    return np.array([np.asarray(model_one(g, ari[j], s[j] * S["linP3"][i], s[j] * S["linP1"][i], S["fz"][i], xp=np)[1])
                     for j, i in enumerate(idx)])
