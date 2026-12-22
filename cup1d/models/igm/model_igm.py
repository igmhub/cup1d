import os
import numpy as np
from cup1d.utils.warn_once import warn_once
from lace.configuration import get_nyx_path
from cup1d.models.igm.mean_flux_class import MeanFlux
from cup1d.models.igm.pressure_class import Pressure
from cup1d.models.igm.thermal_class import Thermal
from cup1d.models.history import DEFAULT_PIVOT_Z
from cup1d.utils.utils import is_number_string
from cup1d.utils.utils import get_path_repo


# Defaults of the options of the IGM prior construction (``fid_igm`` keys of
# the YAML; used when a section omits them, e.g. ``true_igm``).
# Rescalings of tau applied to every MPG simulation in the emulator training
# sets (ForestFlow mpg_hypercube ``arr_val_scaling``; LaCE Cabayol23
# ``scale_tau`` with ``training_val_scaling: all``): ``tau_training_rescalings``.
TAU_TRAINING_RESCALINGS = (0.9, 0.95, 1.0, 1.05, 1.1)
PRIOR_OPTIONS = {
    # redshift about which the slope bounds are set
    "prior_z_pivot": 3.0,
    # percentile over training simulations of their deviation from the fiducial
    "prior_percentile": 95.0,
    # fractional margin added to the amplitude bounds
    "prior_margin": 0.05,
    # slope bounds: +- this factor times the slope that reaches the central
    # amplitude bound at the highest redshift
    "prior_slope_factor": 2.0,
    "tau_training_rescalings": TAU_TRAINING_RESCALINGS,
}



def _history_ratio(z_sim, values_sim, z_fid, values_fid):
    """Simulation history over the fiducial, on the simulation redshifts.

    The fiducial is interpolated linearly in z onto the simulation grid,
    within its own redshift range only; zero or non-finite values are
    dropped.
    """
    z_sim = np.asarray(z_sim, dtype=float)
    values_sim = np.asarray(values_sim, dtype=float)
    z_fid = np.asarray(z_fid, dtype=float)
    values_fid = np.asarray(values_fid, dtype=float)
    good = (z_fid != 0) & np.isfinite(values_fid) & (values_fid != 0)
    if good.sum() < 2:
        return np.array([])
    order = np.argsort(z_fid[good])
    zf, vf = z_fid[good][order], values_fid[good][order]
    inside = (z_sim >= zf[0]) & (z_sim <= zf[-1]) & np.isfinite(values_sim) & (values_sim != 0)
    return values_sim[inside] / np.interp(z_sim[inside], zf, vf)


def _add_filtering_histories(igm_hist):
    """Add ``kF_filt_Mpc`` and ``kF_filt_kms`` to the MPG IGM histories (in place).

    Values: LaCE ``mpg_thermal_histories.csv`` (each simulation's own z_rei, the forest_mpg7a
    training inputs), matched by simulation (every tau rescaling of a simulation shares them); km/s from the
    entry's own ``kF_kms / kF_Mpc``.
    """
    from importlib.resources import files

    path = files("lace.archive").joinpath("mpg_thermal_histories.csv")
    with path.open() as stream:
        table = np.genfromtxt(stream, delimiter=",", names=True, dtype=None, encoding="utf-8")
    filt = {sim: table[table["simulation"] == sim] for sim in np.unique(table["simulation"])}
    for key, entry in igm_hist.items():
        sim = key if key in filt else "_".join(key.split("_")[:2])
        if sim not in filt or "kF_Mpc" not in entry:
            continue
        z, kf = np.asarray(filt[sim]["z"], dtype=float), np.asarray(filt[sim]["kF_filt_Mpc"], dtype=float)
        order = np.argsort(z)
        zs = np.asarray(entry["z"], dtype=float)
        kfilt = np.interp(zs, z[order], kf[order], left=np.nan, right=np.nan)
        kF_Mpc = np.asarray(entry["kF_Mpc"], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            conv = np.where(kF_Mpc != 0, np.asarray(entry["kF_kms"], dtype=float) / kF_Mpc, np.nan)
        good = np.isfinite(kfilt) & np.isfinite(conv)
        entry["kF_filt_Mpc"] = np.where(good, kfilt, 0.0)
        entry["kF_filt_kms"] = np.where(good, kfilt * conv, 0.0)


def _warn_literature_range(label, z):
    """Warn once that a literature fiducial is extrapolated outside its data."""
    warn_once(
        f"{label} fiducial measured for {np.min(z):.1f} <= z <= {np.max(z):.1f}; "
        "outside, its quadratic fit is extrapolated",
        key=("igm_literature_range", label),
    )

class IGM(object):
    """Compose mean-flux, thermal, and pressure IGM history models."""

    def __init__(
        self,
        free_param_names=None,
        pars_igm=None,
        F_model=None,
        T_model=None,
        P_model=None,
    ):
        """Load fiducial IGM histories, priors, and concrete history models.

        Parameters
        ----------
        free_param_names : sequence of str, optional
            Sampled IGM coefficient names.
        pars_igm : mapping
            Native fiducial histories, model labels, coefficient metadata, and
            prior-width controls: ``priors`` (common scaling),
            ``tau_prior_rescalings``, ``tau_training_rescalings``,
            ``prior_z_pivot``, ``prior_percentile``, ``prior_margin`` and
            ``prior_slope_factor`` (see :meth:`set_priors`; defaults
            ``PRIOR_OPTIONS`` when absent), and ``z_0``, the pivot redshift of
            pivot-type histories (default ``DEFAULT_PIVOT_Z`` = 3).
        F_model, T_model, P_model : IGM_model, optional
            Prebuilt mean-flux, thermal, and pressure models.
        """
        # set simulation from which we get fiducial IGM history
        for key in ["mF", "T", "kF"]:
            lab = "label_" + key
            if lab in pars_igm:
                setattr(self, "fid_sim_igm_" + key, pars_igm[lab])
            else:
                setattr(self, "fid_sim_igm_" + key, "mpg_central")

        if "Gauss_priors" in pars_igm:
            Gauss_priors = pars_igm["Gauss_priors"]
        else:
            Gauss_priors = None

        prop_coeffs = {}
        fid_vals = {}
        # the filtering scale is a family of its own only when listed in igm_params (forest_mpg7a)
        self.sample_filtering = "kF_filt_kms" in pars_igm
        for key in ["tau_eff", "gamma", "sigT_kms", "kF_kms"] + (["kF_filt_kms"] if self.sample_filtering else []):
            if key in pars_igm:
                fid_vals[key] = pars_igm[key]
            for key2 in ["otype", "ztype", "znodes"]:
                key3 = key + "_" + key2
                if key3 in pars_igm:
                    prop_coeffs[key3] = pars_igm[key3]
                else:
                    if key3 == "tau_eff_otype":
                        prop_coeffs[key3] = "exp"
                    else:
                        if key3.endswith("otype"):
                            prop_coeffs[key3] = "const"
                        elif key3.endswith("ztype"):
                            prop_coeffs[key3] = "pivot"

        if "priors" in pars_igm:
            fact_priors = pars_igm["priors"]
        else:
            fact_priors = 1.0
        # build the tau_eff prior from the training coverage including the
        # mean-flux rescalings of the emulator training set
        tau_rescalings = bool(pars_igm.get("tau_prior_rescalings", False))
        prior_options = {name: pars_igm.get(name, default) for name, default in PRIOR_OPTIONS.items()}

        fid_igm = self.get_igm(
            sim_igm_mF=self.fid_sim_igm_mF,
            sim_igm_T=self.fid_sim_igm_T,
            sim_igm_kF=self.fid_sim_igm_kF,
        )

        self.set_priors(
            fid_igm, prop_coeffs, fact_priors=fact_priors,
            tau_rescalings=tau_rescalings,
            z_pivot=prior_options["prior_z_pivot"],
            percent=prior_options["prior_percentile"],
            margin=prior_options["prior_margin"],
            slope_factor=prior_options["prior_slope_factor"],
            tau_training_rescalings=prior_options["tau_training_rescalings"],
        )

        self.models = {
            "F_model": F_model,
            "T_model": T_model,
            "P_model": P_model,
        }

        for key in self.models:
            if self.models[key] is None:
                if key == "F_model":
                    model = MeanFlux
                elif key == "T_model":
                    model = Thermal
                elif key == "P_model":
                    model = Pressure

                self.models[key] = model(
                    free_param_names=free_param_names,
                    # pivot of pivot-type histories (fid_igm.z_0)
                    z_0=pars_igm.get("z_0", DEFAULT_PIVOT_Z),
                    fid_igm=fid_igm,
                    fid_vals=fid_vals,
                    prop_coeffs=prop_coeffs,
                    flat_priors=self.priors,
                    Gauss_priors=Gauss_priors,
                )

    def set_fid_igm(self, zs):
        """Evaluate and store the current fiducial IGM histories at redshifts.

        Parameters
        ----------
        zs : array-like
            Redshift grid.

        Returns
        -------
        None
            Sets ``fid_igm`` with tau, gamma, thermal-width, and filtering
            scale histories in their native model units.
        """
        self.fid_igm = {}
        self.fid_igm["z"] = zs
        for key in self.models:
            for key2 in self.models[key].list_coeffs:
                if key2 == "tau_eff":
                    self.fid_igm[key] = self.models[key].get_tau_eff(zs)
                elif key2 == "gamma":
                    self.fid_igm[key] = self.models[key].get_gamma(zs)
                elif key2 == "sigT_kms":
                    self.fid_igm[key] = self.models[key].get_sigT_kms(zs)
                elif key2 == "kF_kms":
                    self.fid_igm[key] = self.models[key].get_kF_kms(zs)
                elif key2 == "kF_filt_kms":
                    self.fid_igm["kF_filt_kms"] = self.models[key].get_kF_kms(zs, name_par="kF_filt_kms")

    @property
    def igm_hist_mpg(self):
        """IGM histories of the MPG simulations, loaded on first use."""
        if getattr(self, "_igm_hist_mpg", None) is None:
            fname = os.path.join(
                get_path_repo("lace"), "data", "sim_suites", "Australia20", "IGM_histories.npy"
            )
            try:
                self._igm_hist_mpg = np.load(fname, allow_pickle=True).item()
            except OSError as error:
                raise ValueError(
                    fname + " not found. You can produce it using LaCE script save_mpg_IGM.py"
                ) from error
            if getattr(self, "sample_filtering", False):
                _add_filtering_histories(self._igm_hist_mpg)
        return self._igm_hist_mpg

    @property
    def igm_hist_nyx(self):
        """IGM histories of the Nyx simulations, loaded on first use.

        Only labels or priors of the Nyx suite read them (and an MPG label
        without pressure smoothing, which falls back on ``nyx_central``).
        """
        if getattr(self, "_igm_hist_nyx", None) is None:
            fname = os.path.join(get_nyx_path(), "IGM_histories.npy")
            try:
                self._igm_hist_nyx = np.load(fname, allow_pickle=True).item()
            except OSError as error:
                raise ValueError(
                    fname + " not found. You can produce it using LaCE script save_nyx_IGM.py"
                ) from error
        return self._igm_hist_nyx

    def get_igm(self, sim_igm_mF=None, sim_igm_T=None, sim_igm_kF=None):
        """Load selected fiducial mean-flux, thermal, and pressure histories.

        Parameters
        ----------
        sim_igm_mF, sim_igm_T, sim_igm_kF : str, optional
            Simulation labels or supported external-history aliases for each
            physical IGM sector.

        Returns
        -------
        dict
            Redshift grids and mean flux, optical depth, thermal width, gamma,
            and filtering scales in their native units.

        Raises
        ------
        ValueError
            If required MPG or Nyx history assets cannot be loaded.
        """

        sim_igms = [sim_igm_mF, sim_igm_T, sim_igm_kF]

        igms_return = {}
        for ii, sim_igm in enumerate(sim_igms):
            if sim_igm[:3] == "mpg":
                igm_hist = self.igm_hist_mpg
            elif sim_igm[:3] == "nyx":
                igm_hist = self.igm_hist_nyx
            elif sim_igm == "kF_both":
                # I dumb model that goes through both lace and nyx
                res_fit = np.array([0.00078134, 0.00028125, 0.15766722])
                zz = np.linspace(1.8, 6, 100)
                igms_return["kF_kms" + "_z"] = zz
                igms_return["kF_kms"] = np.poly1d(res_fit)(zz)
                continue
            elif sim_igm == "Turner24":
                # mean flux only
                if ii != 0:
                    raise ValueError("Turner24 only provides the mean flux (label_mF)")
                from cup1d.models.igm.literature import literature_igm_measurements

                gal21, tu24 = literature_igm_measurements()
                _warn_literature_range("Turner24", tu24["z"])
                igms_return["tau_eff_z"] = tu24["z"]
                igms_return["mF"] = tu24["mF"]
                igms_return["tau_eff"] = -np.log(tu24["mF"])
                igms_return["F_suite"] = "mpg"
                continue
            elif sim_igm == "Gaikwad21":
                # mean flux (label_mF) or temperature (label_T), each sector
                # on its own; no pressure smoothing
                if ii == 2:
                    raise ValueError("Gaikwad21 does not provide kF (label_kF)")
                from lace.cosmo.thermal_broadening import thermal_broadening_kms
                from cup1d.models.igm.literature import literature_igm_measurements

                gal21, tu24 = literature_igm_measurements()
                _warn_literature_range("Gaikwad21", gal21["z"])
                if ii == 0:
                    igms_return["tau_eff_z"] = gal21["z"]
                    igms_return["mF"] = gal21["mF"]
                    igms_return["tau_eff"] = -np.log(gal21["mF"])
                    igms_return["F_suite"] = "mpg"
                else:
                    igms_return["sigT_kms_z"] = gal21["z"]
                    igms_return["gamma_z"] = gal21["z"]
                    # literature_igm_measurements stores T0 in units of 1e4 K; the broadening needs K
                    igms_return["sigT_kms"] = thermal_broadening_kms(gal21["T0"] * 1e4)
                    igms_return["gamma"] = gal21["gamma"]
                    igms_return["T_suite"] = "mpg"
                continue
            elif sim_igm in ("Turner24_smooth", "Gaikwad21_smooth"):
                raise ValueError(
                    f"{sim_igm} was removed: every fiducial history is already "
                    f"smoothed by a quadratic fit (use {sim_igm[:-7]})"
                )
            elif sim_igm in self.igm_hist_nyx:
                igm_hist = self.igm_hist_nyx
            else:
                raise ValueError(f"unknown IGM history {sim_igm!r}")

            if sim_igm not in igm_hist:
                igm_return = igm_hist[sim_igm + "_0"]
            else:
                igm_return = igm_hist[sim_igm]

            if ii == 0:
                igms_return["tau_eff_z"] = igm_return["z"]
                igms_return["tau_eff"] = igm_return["tau_eff"]
                igms_return["mF"] = igm_return["mF"]
                igms_return["F_suite"] = sim_igm
            elif ii == 1:
                igms_return["sigT_kms_z"] = igm_return["z"]
                igms_return["sigT_kms"] = igm_return["sigT_kms"]
                igms_return["sigT_Mpc"] = igm_return["sigT_Mpc"]
                igms_return["gamma_z"] = igm_return["z"]
                igms_return["gamma"] = igm_return["gamma"]
                igms_return["T_suite"] = sim_igm
            elif ii == 2:
                igms_return["kF_kms_z"] = igm_return["z"]
                igms_return["kF_kms"] = igm_return["kF_kms"]
                igms_return["kF_Mpc"] = igm_return["kF_Mpc"]
                igms_return["P_suite"] = sim_igm
                if getattr(self, "sample_filtering", False):
                    if "kF_filt_kms" not in igm_return:
                        raise ValueError(f"no filtering-scale history for {sim_igm} (sampled kF_filt_kms)")
                    igms_return["kF_filt_kms_z"] = igm_return["z"]
                    igms_return["kF_filt_kms"] = igm_return["kF_filt_kms"]

            # important for nyx simulations, not all have kF
            # if so, we assign the values for nyx_central
            if np.sum(igm_return["kF_kms"] != 0) == 0:
                igms_return["kF_kms_z"] = igm_hist["nyx_central"]["z"]
                igms_return["kF_Mpc"] = igm_hist["nyx_central"]["kF_Mpc"]
                igms_return["kF_kms"] = igm_hist["nyx_central"]["kF_kms"]
                igms_return["P_suite"] = "nyx_central"

        return igms_return

    def set_priors(
        self, fid_igm, prop_coeffs, fact_priors=1.0, z_pivot=3, percent=95,
        tau_rescalings=False, margin=0.05, slope_factor=2.0,
        tau_training_rescalings=TAU_TRAINING_RESCALINGS,
    ):
        """Set broad native uniform priors for every modeled IGM history.

        This is only important for giving the minimizer and the sampler a uniform
        prior that it is not too broad. The metric below takes care of the real priors

        Each bound is the ``percent`` percentile over training simulations of
        their largest deviation from the fiducial history, with a fractional
        ``margin`` (YAML ``prior_percentile``, ``prior_margin``). The slope
        bounds are ``+- slope_factor`` times the slope reaching the central
        amplitude bound at the highest redshift from ``z_pivot`` (YAML
        ``prior_slope_factor``, ``prior_z_pivot``). With ``tau_rescalings``,
        the ``tau_eff`` deviations of MPG simulations include the mean-flux
        rescalings of the emulator training set (``tau_training_rescalings``):
        each simulation enters with its tau history multiplied by the smallest
        and largest rescaling, which adds their logarithms to the logarithmic
        bounds. ``fact_priors`` (YAML ``priors``) scales the amplitude bounds.
        """
        upper = 1 + margin
        lower = 1 - margin

        self.priors = {}
        for par in fid_igm:
            if (par == "val_scaling") | (par.endswith("_z") | par.endswith("_suite")):
                continue

            if (par == "mF") | (par == "tau_eff"):
                z = fid_igm["tau_eff_z"]
                otype = prop_coeffs["tau_eff_otype"]
                emu_suite = fid_igm["F_suite"]
            elif (par == "kF_Mpc") | (par == "kF_kms"):
                z = fid_igm["kF_kms_z"]
                otype = prop_coeffs["kF_kms_otype"]
                emu_suite = fid_igm["P_suite"]
            elif par == "kF_filt_kms":
                z = fid_igm["kF_filt_kms_z"]
                otype = prop_coeffs["kF_filt_kms_otype"]
                emu_suite = fid_igm["P_suite"]
            elif par == "gamma":
                z = fid_igm["gamma_z"]
                otype = prop_coeffs["gamma_otype"]
                emu_suite = fid_igm["T_suite"]
            elif (par == "sigT_Mpc") | (par == "sigT_kms"):
                z = fid_igm["sigT_kms_z"]
                otype = prop_coeffs["sigT_kms_otype"]
                emu_suite = fid_igm["T_suite"]

            if emu_suite.startswith("mpg"):
                all_igm = self.igm_hist_mpg
            elif emu_suite.startswith("nyx"):
                all_igm = self.igm_hist_nyx
            else:
                raise ValueError(f"unknown simulation suite {emu_suite!r}")

            res_div = np.zeros((len(all_igm), 2))
            for ii, sim in enumerate(all_igm):
                if (sim in ["accel2"]) | (np.char.isnumeric(sim[-1]) == False):
                    continue

                string_split = sim.split("_")
                sim_label = string_split[0] + "_" + string_split[1]
                if is_number_string(sim_label[-1]) == False:
                    continue

                if par not in all_igm[sim]:
                    continue
                # the fiducial on the simulation's redshifts (a literature
                # fiducial has its own grid), without extrapolation
                ratio = _history_ratio(all_igm[sim]["z"], all_igm[sim][par], z, fid_igm[par])
                if len(ratio) == 0:
                    continue

                res_div[ii, 0] = np.max(ratio)
                res_div[ii, 1] = np.min(ratio)
                if tau_rescalings and par == "tau_eff" and emu_suite.startswith("mpg"):
                    res_div[ii, 0] *= max(tau_training_rescalings)
                    res_div[ii, 1] *= min(tau_training_rescalings)

            _ = np.argwhere(
                np.isfinite(res_div[:, 0])
                & (res_div[:, 0] != 0)
                & (np.abs(res_div[:, 0]) != 1)
            )[:, 0]
            if len(_) == 0:
                raise ValueError(f"no simulation constrains the prior of {par}")
                continue

            if otype == "exp":
                y0_max = np.abs(np.log(np.percentile(np.abs(res_div[_, 0]), percent)))
            elif otype == "const":
                y0_max = np.percentile(res_div[_, 0], percent)
            else:
                raise ValueError("otype must be 'exp' or 'const'", par)

            _ = np.argwhere(
                np.isfinite(res_div[:, 1])
                & (res_div[:, 1] != 0)
                & (np.abs(res_div[:, 1]) != 1)
            )[:, 0]
            if len(_) == 0:
                raise ValueError(f"no simulation constrains the prior of {par}")
                continue

            if otype == "exp":
                y0_min = np.abs(
                    np.log(np.percentile(1 / np.abs(res_div[_, 1]), percent))
                )
            elif otype == "const":
                y0_min = np.percentile(res_div[_, 1], 100 - percent)

            y0_cen = 0.5 * (y0_max + y0_min)
            if otype == "exp":
                y1 = y0_cen / np.log((1 + z.max()) / (1 + z_pivot))
                self.priors[par] = [
                    [-y1 * slope_factor, y1 * slope_factor],
                    [-y0_min * upper * fact_priors, y0_max * upper * fact_priors],
                ]
            elif otype == "const":
                y1 = y0_cen / ((1 + z.max()) / (1 + z_pivot))
                fact = fact_priors - 1
                self.priors[par] = [
                    [-y1 * slope_factor, y1 * slope_factor],
                    [y0_min * lower * (1 - fact), y0_max * upper * (1 + fact)],
                ]

    # def set_metric(self, emu_igm_params, tol_factor=95):
    #     # get all individual points separately

    #     all_points = {}
    #     for par in emu_igm_params:
    #         if par not in ["Delta2_p", "n_p", "alpha_p"]:
    #             all_points[par] = []

    #     for key in self.all_igm:
    #         if key[4].isdigit():
    #             # distance between tau scalings for mpg is too small
    #             if (key[:3] == "mpg") and (key[-1] != "0"):
    #                 continue
    #             for par in all_points:
    #                 ind_use = np.argwhere(self.all_igm[key][par] != 0)[:, 0]
    #                 all_points[par].append(self.all_igm[key][par][ind_use])

    #     for key in all_points:
    #         all_points[key] = np.concatenate(all_points[key])

    #     # compute the maximum distance between training points
    #     min_dist = {}

    #     # get closest point to each IGM point
    #     for key in all_points:
    #         npoints = all_points[key].shape[0]
    #         min_dist[key] = np.zeros(npoints)
    #         for ii in range(npoints):
    #             dist = np.abs(all_points[key][ii] - all_points[key])
    #             _ = dist != 0
    #             min_dist[key][ii] = dist[_].min()

    #     # get most distant of closest points
    #     max_dist = {}
    #     for key in min_dist:
    #         max_dist[key] = min_dist[key].max()

    #     # define function to get normalizer distance from new points
    #     def metric_par(p0):
    #         dist = (
    #             ((p0["mF"] - all_points["mF"]) / max_dist["mF"]) ** 2
    #             + (
    #                 (p0["sigT_Mpc"] - all_points["sigT_Mpc"])
    #                 / max_dist["sigT_Mpc"]
    #             )
    #             ** 2
    #             + ((p0["gamma"] - all_points["gamma"]) / max_dist["gamma"]) ** 2
    #             + ((p0["kF_Mpc"] - all_points["kF_Mpc"]) / max_dist["kF_Mpc"])
    #             ** 2
    #         )
    #         return np.sqrt(dist)

    #     # find maximum normalized distance between training points
    #     dist_norm = np.zeros(npoints)

    #     for ii in range(npoints):
    #         p0 = {}
    #         for key in all_points:
    #             p0[key] = all_points[key][ii]
    #         res = metric_par(p0)
    #         _ = res != 0
    #         dist_norm[ii] = res[_].min()

    #     # max_dist_norm = dist_norm.max() * tol_factor
    #     max_dist_norm = np.percentile(dist_norm, tol_factor)

    #     def metric_par(p0):
    #         dist = (
    #             ((p0["mF"] - all_points["mF"]) / max_dist["mF"]) ** 2
    #             + (
    #                 (p0["sigT_Mpc"] - all_points["sigT_Mpc"])
    #                 / max_dist["sigT_Mpc"]
    #             )
    #             ** 2
    #             + ((p0["gamma"] - all_points["gamma"]) / max_dist["gamma"]) ** 2
    #             + ((p0["kF_Mpc"] - all_points["kF_Mpc"]) / max_dist["kF_Mpc"])
    #             ** 2
    #         )
    #         return np.sqrt(dist.min()) / max_dist_norm

    # return metric_par
