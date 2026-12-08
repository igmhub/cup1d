import numpy as np
from warnings import warn

from cup1d.p1ds.base_p1d_data import BaseDataP1D
from lace.emulator.smoothing_manager import apply_smoothing

# fractions of the smoothing kmax_Mpc between which the smoothed simulation P1D
# is blended into the raw one (see BaseMockP1D.set_smoothing_Mpc)
SMOOTH_BLEND = (0.7, 0.95)


def reference_layout(data_cov_label, cov_data=None, add_syst=True, p1d_fname=None):
    """Observational data set whose grids and covariance a mock copies.

    Parameters
    ----------
    data_cov_label : str
        ``Chabanier2019``, ``PD2013``, ``Karacayli2022`` or a DESI DR1 label.
    cov_data : BaseDataP1D, optional
        Already configured reference (e.g. built by
        :func:`cup1d.p1ds.factory.set_p1d` with the analysis scale cuts); it
        is returned unchanged. Without it, the reader defaults are used.
    add_syst : bool, default: True
        Include systematic errors (Chabanier2019 and PD2013 only).
    p1d_fname : str or path-like, optional
        Explicit DESI measurement file.

    Returns
    -------
    BaseDataP1D
    """
    if cov_data is not None:
        return cov_data
    from cup1d.p1ds.observations import (
        data_PD2013,
        data_Chabanier2019,
        data_Karacayli2022,
        data_DESIY1,
    )

    if data_cov_label == "Chabanier2019":
        return data_Chabanier2019.P1D_Chabanier2019(add_syst=add_syst)
    if data_cov_label == "PD2013":
        return data_PD2013.P1D_PD2013(add_syst=add_syst)
    if data_cov_label == "Karacayli2022":
        return data_Karacayli2022.P1D_Karacayli2022()
    if data_cov_label.startswith("DESIY1"):
        return data_DESIY1.P1D_DESIY1(data_label=data_cov_label, p1d_fname=p1d_fname)
    raise ValueError("Unknown data_cov_label", data_cov_label)


def reference_bin_edges(reference, zs, k_ikms):
    """Bin edges of the reference data set for a mock's redshifts and k.

    Each mock redshift takes the nearest reference redshift and each mock
    wavenumber must be one of its bin centres (mocks keep a subset of them).

    Parameters
    ----------
    reference : BaseDataP1D
        Reference data set with ``k_ikms_min`` and ``k_ikms_max``.
    zs : array_like
        Mock redshifts.
    k_ikms : sequence of ndarray
        Mock wavenumbers per redshift, in ``s / km``.

    Returns
    -------
    tuple of list of ndarray or (None, None)
        Lower and upper edges per redshift; ``(None, None)`` when the
        reference has no edges or a wavenumber is not a reference centre
        (the edges are then inferred from the k spacing, as before).
    """
    ref_min = getattr(reference, "k_ikms_min", None)
    ref_max = getattr(reference, "k_ikms_max", None)
    if ref_min is None or ref_max is None or len(ref_min) != len(reference.z):
        return None, None
    lower, upper = [], []
    for z, k in zip(zs, k_ikms):
        iz = int(np.argmin(np.abs(np.asarray(reference.z) - z)))
        centres = np.asarray(reference.k_ikms[iz])
        index = np.array([np.argmin(np.abs(centres - kk)) for kk in np.atleast_1d(k)])
        if len(index) == 0 or not np.allclose(centres[index], k, rtol=1e-10, atol=0):
            return None, None
        lower.append(np.asarray(ref_min[iz])[index])
        upper.append(np.asarray(ref_max[iz])[index])
    return lower, upper


class BaseMockP1D(BaseDataP1D):
    """Base container for mock one-dimensional power-spectrum measurements."""

    def __init__(
        self,
        zs,
        k_ikms,
        P1D_kms,
        cov_P1D_kms,
        full_zs=None,
        full_P1D_kms=None,
        full_cov_kms=None,
        full_cov_stat_kms=None,
        cov_stat=None,
        add_noise=False,
        seed=0,
        z_min=0,
        z_max=10,
        theory=None,
        k_ikms_min=None,
        k_ikms_max=None,
    ):
        """Initialize a mock P1D measurement, optionally adding Gaussian noise.

        Parameters
        ----------
        zs : array_like of float
            Redshift-bin centers.
        k_ikms : sequence of ndarray
            Per-redshift wavenumber grids in ``s / km``.
        P1D_kms : sequence of ndarray
            Noise-free P1D measurements in ``km / s``.
        cov_P1D_kms : sequence of ndarray
            Per-redshift covariance blocks in ``(km / s)**2``.
        full_zs, full_P1D_kms, full_cov_kms, full_cov_stat_kms, cov_stat
            Optional concatenated and statistical-only data products forwarded
            to :class:`BaseDataP1D`.
        add_noise : bool, default: False
            Draw one correlated Gaussian realization in each redshift bin.
        seed : int, default: 0
            Seed used for the independent per-redshift random draws.
        z_min, z_max : float, default: 0, 10
            Inclusive redshift range retained by the base container.
        theory : object, optional
            Theory object used to store the cosmological and IGM truth values.
        k_ikms_min, k_ikms_max : sequence of ndarray, optional
            Bin edges in ``s / km`` (e.g. of the reference data set); inferred
            from the k spacing when omitted.
        """

        if add_noise:
            warn("Perturbing data by adding Gaussian noise")
            Pk_perturb_kms = self.get_Pk_iz_perturbed(P1D_kms, cov_P1D_kms, seed=seed)
        else:
            Pk_perturb_kms = P1D_kms

        if theory is not None:
            # truth at the redshifts kept below (Likelihood.set_truth aligns
            # the truth and fiducial IGM by these redshifts)
            truth_zs = np.asarray(zs)
            self.set_truth(theory, truth_zs[(truth_zs >= z_min) & (truth_zs <= z_max)])

        super().__init__(
            zs,
            k_ikms,
            Pk_perturb_kms,
            cov_P1D_kms,
            z_min=z_min,
            z_max=z_max,
            full_zs=full_zs,
            full_P1D_kms=full_P1D_kms,
            full_cov_kms=full_cov_kms,
            full_cov_stat_kms=full_cov_stat_kms,
            cov_stat=cov_stat,
            k_ikms_min=k_ikms_min,
            k_ikms_max=k_ikms_max,
        )

    def get_Pk_iz_perturbed(self, P1D_kms, cov_P1D_kms, nsamples=1, seed=0):
        """Draw correlated Gaussian P1D realizations independently by redshift.

        Parameters
        ----------
        P1D_kms : sequence of ndarray
            Mean P1D vectors in ``km / s``.
        cov_P1D_kms : sequence of ndarray
            Matching covariance blocks with shape ``(nk, nk)`` in
            ``(km / s)**2``.
        nsamples : int, default: 1
            Number of draws in every redshift bin.
        seed : int, default: 0
            Seed for NumPy's random generator.

        Returns
        -------
        list of ndarray
            One vector of shape ``(nk,)`` per redshift when ``nsamples == 1``;
            otherwise arrays of shape ``(nsamples, nk)``.  Cross-redshift
            covariance is not sampled.
        """

        rng = np.random.default_rng(seed)
        Pk_iz_perturb = []

        for iz in range(len(P1D_kms)):
            _ = rng.multivariate_normal(P1D_kms[iz], cov_P1D_kms[iz], nsamples)
            if nsamples == 1:
                Pk_iz_perturb.append(_[0])
            else:
                Pk_iz_perturb.append(_)

        return Pk_iz_perturb

    def set_smoothing_Mpc(self, emulator, list_data_Mpc, fprint=print):
        """Smooth externally supplied P1D arrays expressed in comoving units.

        Parameters
        ----------
        emulator : object
            Emulator defining the smoothing calibration.
        list_data_Mpc : list of dict
            One dictionary per redshift containing ``k_iMpc`` in ``1 / Mpc``
            and ``P1D_Mpc`` in ``Mpc``.
        fprint : callable, default: print
            Status-reporting callback forwarded to the smoothing helper.

        Returns
        -------
        list of dict
            Input dictionaries, with ``P1D_Mpc`` replaced by
            ``P1D_Mpc_smooth`` where the helper provided a smoothed result.
        """

        apply_smoothing(emulator, list_data_Mpc, fprint=fprint)
        # The smoothing is calibrated up to emulator.kmax_Mpc (4.25/Mpc for
        # CH24_mpgcen_gpr) and extrapolates badly above it (10-30% at
        # 4-7/Mpc, the high-resolution range), while the simulation P1D is
        # already smooth there (< 0.5% scatter at 2-4/Mpc): keep the smoothed
        # P1D below SMOOTH_BLEND[0] * kmax, the raw one above
        # SMOOTH_BLEND[1] * kmax, and blend linearly in between.
        kmax = getattr(emulator, "kmax_Mpc", None)
        for ii in range(len(list_data_Mpc)):
            entry = list_data_Mpc[ii]
            if "P1D_Mpc_smooth" not in entry:
                continue
            smooth = np.asarray(entry["P1D_Mpc_smooth"], dtype=float)
            if kmax is not None:
                k = np.asarray(entry["k_iMpc"], dtype=float)
                lo, hi = SMOOTH_BLEND[0] * kmax, SMOOTH_BLEND[1] * kmax
                w = np.clip((k - lo) / (hi - lo), 0.0, 1.0)
                smooth = (1 - w) * smooth + w * np.asarray(entry["P1D_Mpc"], dtype=float)
            entry["P1D_Mpc"] = smooth

        return list_data_Mpc

    def set_truth(self, theory, zs):
        """Record cosmological, linear-power, and IGM truth values.

        Parameters
        ----------
        theory : object
            Cup1D theory object with initialized fiducial cosmology and IGM
            models.
        zs : array_like of float
            Redshifts at which to evaluate the IGM history.

        Notes
        -----
        The method replaces :attr:`truth` with ``cosmo``, ``linP``, and ``igm``
        mappings.  Thermal velocity and pressure scales are recorded in
        ``km / s`` and ``s / km``, respectively.
        """
        # setup fiducial cosmology
        self.truth = {}

        sim_cosmo = theory.fid_cosmo["cosmo"]
        background = sim_cosmo.get_background_params()
        primordial = sim_cosmo.get_primordial_params()

        self.truth["cosmo"] = {
            "ombh2": background["ombh2"],
            "omch2": background["omch2"],
            "As": primordial["As"],
            "ns": primordial["ns"],
            "nrun": primordial["nrun"],
            "H0": sim_cosmo.get_H0(),
            "mnu": sim_cosmo.get_mnu(),
        }

        self.truth["linP"] = {}
        cosmo_params = ["Delta2_star", "n_star", "alpha_star"]
        for par in cosmo_params:
            self.truth["linP"][par] = theory.fid_cosmo["linP_params"][par]

        truth_z = np.asarray(zs)
        self.truth["igm"] = {
            "z": truth_z,
            "tau_eff": theory.model_igm.models["F_model"].get_tau_eff(
                truth_z
            ),
            "gamma": theory.model_igm.models["T_model"].get_gamma(truth_z),
            "sigT_kms": theory.model_igm.models["T_model"].get_sigT_kms(
                truth_z
            ),
            "kF_kms": theory.model_igm.models["P_model"].get_kF_kms(truth_z),
        }

    # def _get_cosmo(self, nyx_version="Jul2024"):
    #     # get cosmology
    #     fname = get_nyx_path() / ("nyx_emu_cosmo_" + nyx_version + ".npy")
    #     data_cosmo = np.load(fname, allow_pickle=True)

    #     true_cosmo = None
    #     for ii in range(len(data_cosmo)):
    #         if data_cosmo[ii]["sim_label"] == self.input_sim:
    #             true_cosmo = camb_cosmo.get_Nyx_cosmology(
    #                 data_cosmo[ii]["cosmo_params"]
    #             )
    #             break
    #     if true_cosmo is None:
    #         raise ValueError(f"Cosmo not found in {fname} for {self.input_sim}")

    #     return true_cosmo

    # def _get_igm(self):
    #     """Load IGM history"""
    #     fname = get_nyx_path() / "IGM_histories.npy"
    #     igm_hist = np.load(fname, allow_pickle=True).item()
    #     if self.input_sim not in igm_hist:
    #         raise ValueError(
    #             self.input_sim
    #             + " not found in "
    #             + fname
    #             + r"\n Check out the LaCE script save_"
    #             + self.input_sim[:3]
    #             + "_IGM.py"
    #         )
    #     else:
    #         true_igm = igm_hist[self.input_sim]

    #     return true_igm
