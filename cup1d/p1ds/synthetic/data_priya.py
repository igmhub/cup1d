"""Mocks from the high-resolution PRIYA simulations (``data/priya``, see its README)."""

from pathlib import Path

import h5py
import numpy as np

from cup1d.p1ds.synthetic.data_accel2 import Accel2_P1D
from cup1d.utils.utils import get_path_repo
from lace.cosmo.thermal_broadening import thermal_broadening_kms

PRIYA_SIMS = ("priya_0", "priya_1", "priya_2")

_FLUX_FILE = "mf_emulator_flux_vectors_tau1000000.hdf5"
_TEMPERATURE_FILE = "emulator_meanT.hdf5"
# columns of the simulation parameters (emulator_params.json); the flux file has tau0 before them
_PARAMS = ("ns", "Ap", "herei", "heref", "alphaq", "hub", "omegamh2", "hireionz", "bhfeedback")
_OMBH2 = 0.0224  # fixed in the suite
_KP_AP = 2 * np.pi / 8  # pivot of Ap [1/Mpc]
_KP_AS = 0.05  # pivot of As [1/Mpc]


def _folder(folder=None):
    return Path(folder) if folder is not None else Path(get_path_repo("cup1d")) / "data" / "priya" / "hires"


def _sim_index(sim_label):
    if sim_label not in PRIYA_SIMS:
        raise ValueError(f"{sim_label!r} is not a PRIYA simulation; available: {PRIYA_SIMS}")
    return PRIYA_SIMS.index(sim_label)


def priya_params(sim_label, folder=None):
    """Input parameters of a PRIYA simulation (names of ``emulator_params.json``)."""
    with h5py.File(_folder(folder) / _TEMPERATURE_FILE, "r") as f:
        return dict(zip(_PARAMS, map(float, f["params"][_sim_index(sim_label)])))


def priya_cosmo_params(sim_label, folder=None):
    """LaCE/CAMB parameters of a PRIYA simulation (flat, massless neutrinos).

    PRIYA quotes the primordial amplitude ``Ap`` at 2 pi / 8 = 0.785 / Mpc; without
    running, ``As`` at 0.05 / Mpc is ``Ap (0.05 / 0.785)^(ns - 1)``.
    """
    p = priya_params(sim_label, folder)
    return {
        "H0": 100 * p["hub"],
        "mnu": 0.0,
        "omch2": p["omegamh2"] - _OMBH2,
        "ombh2": _OMBH2,
        "omk": 0.0,
        "As": p["Ap"] * (_KP_AS / _KP_AP) ** (p["ns"] - 1),
        "ns": p["ns"],
        "nrun": 0.0,
        "pivot_scalar": _KP_AS,
        "w": -1,
    }


def load_data(sim_label, tau0=1.0, folder=None):
    """P1D snapshots of a PRIYA simulation, as LaCE testing data.

    Parameters
    ----------
    sim_label : {"priya_0", "priya_1", "priya_2"}
        Simulation, in the order of the PRIYA files.
    tau0 : float, default: 1.0
        Mean optical depth in units of 0.0023 (1+z)^3.65. The closest of the 10 stored
        values (0.656 to 1.296, step 0.071) is used, without interpolation: 1.011 by default.
    folder : str or path-like, optional
        Folder of the PRIYA files; default ``data/priya/hires`` of cup1d.

    Returns
    -------
    list of dict
        One entry per redshift, increasing from 2.2 to 4.6: ``z``, ``k_iMpc`` [1/Mpc],
        ``P1D_Mpc`` [Mpc], ``dkms_diMpc``, ``mF``, ``T0`` [K], ``sigT_Mpc`` [Mpc] and
        ``val_scaling`` (the tau0 used). ``gamma`` and ``kF_Mpc`` are NaN (not published).
    """
    folder = _folder(folder)
    isim = _sim_index(sim_label)
    params = priya_params(sim_label, folder)

    with h5py.File(folder / _FLUX_FILE, "r") as f:
        all_params = f["params"][:]
        rows = np.flatnonzero(np.all(np.isclose(all_params[:, 1:], list(params.values()), rtol=1e-6, atol=0), axis=1))
        if len(rows) == 0:
            raise ValueError(f"{sim_label}: its parameters are not in {folder / _FLUX_FILE}")
        row = rows[np.argmin(np.abs(all_params[rows, 0] - tau0))]
        tau0 = float(all_params[row, 0])
        zs = f["zout"][:]
        k_hiMpc = f["kfmpc"][:]
        k_ikms = f["kfkms"][row]
        p1d_kms = f["flux_vectors"][row].reshape(len(zs), len(k_hiMpc))
    with h5py.File(folder / _TEMPERATURE_FILE, "r") as f:
        z_temp, temp = f["zout"][:], f["meanT"][isim]

    records = []
    for iz in np.argsort(zs):
        z = float(np.round(zs[iz], 4))
        k_iMpc = k_hiMpc * params["hub"]
        # H(z) / (1 + z) of the simulation, from its two k grids
        dkms_diMpc = float(np.mean(k_iMpc / k_ikms[iz]))
        T0 = float(temp[np.argmin(np.abs(z_temp - z))])
        records.append({
            "sim_label": sim_label,
            "z": z,
            "k_iMpc": k_iMpc,
            "P1D_Mpc": p1d_kms[iz] / dkms_diMpc,
            "dkms_diMpc": dkms_diMpc,
            "mF": float(np.exp(-tau0 * 0.0023 * (1 + z) ** 3.65)),
            "T0": T0,
            "sigT_Mpc": float(thermal_broadening_kms(T0) / dkms_diMpc),
            "gamma": np.nan,
            "kF_Mpc": np.nan,
            "val_scaling": tau0,
        })
    return records


class Priya_P1D(Accel2_P1D):
    """Mock P1D from a PRIYA simulation, on the layout of an observational data set.

    As :class:`Accel2_P1D` with ``interp_to_cov=True``, but keeping only the reference
    bins that the simulation covers: redshifts of its snapshots (2.2 to 4.6) and bins
    whose upper edge is below its highest k (5.34 h/Mpc, 0.04-0.06 s/km), where
    ACCEL2 mocks would continue as a power law. With ``emu_cov_p1d: spline`` the
    spline of the emulator covariance still uses that extension beyond the kept bins.
    """

    def __init__(self, theory, testing_data=None, input_sim="priya_0", interp_to_cov=True, **kwargs):
        if testing_data is None:
            testing_data = load_data(input_sim)
        if not interp_to_cov:
            raise ValueError("PRIYA mocks are only available on the reference layout (interp_to_cov=True)")
        super().__init__(theory, testing_data=testing_data, input_sim=input_sim, interp_to_cov=True, **kwargs)

    def _load_p1d_to_cov(self, theory, p1d_fname=None):
        """Mock on the reference layout, without the bins outside the simulation's z and k range."""
        zs, k_ikms, P1D_kms, cov, cov_stat, _, full_P1D_kms, full_cov, full_cov_stat = (
            super()._load_p1d_to_cov(theory, p1d_fname=p1d_fname))
        z_sim = np.array([r["z"] for r in self.testing_data])
        kmax_iMpc = min(np.max(r["k_iMpc"]) for r in self.testing_data)
        k_upper = getattr(self.reference, "k_ikms_max", None)
        if k_upper is None:
            k_upper = k_ikms

        keep = []
        for iz, z in enumerate(zs):
            dkms_diMpc = theory.fid_cosmo["cosmo"].get_dkms_dMpc(z)
            covered = np.isclose(z_sim, z, atol=1e-3).any()
            keep.append(covered & (np.asarray(k_upper[iz]) * dkms_diMpc <= kmax_iMpc))
        kept_z = [iz for iz, mask in enumerate(keep) if mask.any()]
        if not kept_z:
            raise ValueError(f"{self.input_sim}: no bin of {self.data_cov_label} within the simulation range")
        dropped = sum(int(np.sum(~mask)) for mask in keep)
        if dropped:
            print(f"mock {self.input_sim}: {dropped} of {len(full_P1D_kms)} bins of {self.data_cov_label} "
                  "outside the simulation's z and k range dropped")

        full = np.concatenate(keep)
        self._p1d_functions = [self._p1d_functions[iz] for iz in kept_z]
        return (
            np.array([zs[iz] for iz in kept_z]),
            [k_ikms[iz][keep[iz]] for iz in kept_z],
            [P1D_kms[iz][keep[iz]] for iz in kept_z],
            [cov[iz][np.ix_(keep[iz], keep[iz])] for iz in kept_z],
            [cov_stat[iz][np.ix_(keep[iz], keep[iz])] for iz in kept_z],
            np.concatenate([np.full(int(keep[iz].sum()), zs[iz]) for iz in kept_z]),
            full_P1D_kms[full],
            full_cov[np.ix_(full, full)],
            full_cov_stat[np.ix_(full, full)],
        )
