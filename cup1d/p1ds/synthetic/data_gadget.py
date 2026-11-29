import numpy as np
from scipy.interpolate import interp1d, RegularGridInterpolator

from cup1d.p1ds.synthetic.base_p1d_mock import BaseMockP1D
from cup1d.models.observation import apply_observation_model
from cup1d.p1ds.observations import (
    data_PD2013,
    data_Chabanier2019,
    data_Karacayli2022,
    data_DESIY1,
)


class Gadget_P1D(BaseMockP1D):
    """Load an MP-Gadget simulation as a mock P1D data object.

    The mock can use PD2013 or Chabanier2019 covariance layouts while
    preserving the simulation P1D prediction as its central measurement.
    """

    def __init__(
        self,
        theory,
        testing_data,
        apply_smoothing=True,
        input_sim="mpg_central",
        data_cov_label="Chabanier2019",
        add_syst=True,
        add_noise=False,
        seed=0,
        z_min=0,
        z_max=10,
        p1d_fname=None,
        path_data=None,
        interp_to_cov=False,
    ):
        """Build an MP-Gadget mock P1D on an observational covariance layout.

        Parameters
        ----------
        theory : object
            Initialized Cup1D theory for smoothing, coordinate conversion,
            contaminants, and truth metadata.
        testing_data : sequence of dict
            Simulation P1D records containing ``z``, ``k_iMpc``, ``P1D_Mpc``,
            and ``dkms_diMpc``.
        apply_smoothing : bool, default: True
            Apply the emulator's calibrated P1D smoothing.
        input_sim : str, default: "mpg_central"
            Simulation label saved in truth metadata.
        data_cov_label : str, default: "Chabanier2019"
            Observational covariance and target-sampling product.
        add_syst, add_noise : bool, default: True, False
            Include reference systematics and optionally draw correlated noise.
        seed : int, default: 0
            Random seed used for a noise realization.
        z_min, z_max : float, default: 0, 10
            Inclusive output redshift limits.
        p1d_fname : str or path-like, optional
            Explicit DESI reference P1D file when relevant.
        path_data : str or path-like, optional
            Reserved input-data path compatibility argument.
        interp_to_cov : bool, default: False
            Interpolate P1D to covariance grids when true; otherwise map the
            covariance sampling to native simulation redshifts and scales.
        """

        # covariance matrix settings
        self.add_syst = add_syst
        self.data_cov_label = data_cov_label
        self.input_sim = input_sim

        if apply_smoothing:
            self.testing_data = super().set_smoothing_Mpc(theory.emulator, testing_data)
        else:
            print("No smoothing is applied")
            self.testing_data = testing_data

        # store cosmology used in the simulation
        dkms_diMpc = []
        for ii in range(len(testing_data)):
            dkms_diMpc.append(testing_data[ii]["dkms_diMpc"])
        self.dkms_diMpc = np.array(dkms_diMpc)

        if interp_to_cov:
            prepare_mock = self._load_p1d_to_cov
        else:
            prepare_mock = self._load_p1d
        (
            zs,
            k_ikms,
            P1D_kms,
            cov,
            cov_stat,
            full_zs,
            full_P1D_kms,
            full_cov_kms,
            full_cov_stat_kms,
        ) = prepare_mock(theory, p1d_fname=p1d_fname)

        # set theory (just to save truth)
        zs = np.array(zs)
        theory.model_igm.set_fid_igm(zs)
        theory.set_fid_cosmo(zs)

        # apply the observation model at the fiducial nuisance values, as the
        # theory does: (C_HCD C_mul IC P + C_add) C_res
        mF = theory.model_igm.models["F_model"].get_mean_flux(zs)
        # one value per data redshift (fid_cosmo["dkms_diMpc"] also has z_star)
        dkms_diMpc = theory.fid_cosmo["cosmo"].get_dkms_dMpc(zs)
        P1D_kms, _ = apply_observation_model(
            theory.model_cont, theory.model_syst, zs, k_ikms, P1D_kms, mF, dkms_diMpc
        )
        full_P1D_kms = np.concatenate(P1D_kms)

        # setup base class
        super().__init__(
            zs,
            k_ikms,
            P1D_kms,
            cov,
            full_zs=full_zs,
            full_P1D_kms=full_P1D_kms,
            full_cov_kms=full_cov_kms,
            full_cov_stat_kms=full_cov_stat_kms,
            cov_stat=cov_stat,
            add_noise=add_noise,
            seed=seed,
            z_min=z_min,
            z_max=z_max,
            theory=theory,
        )

        return

    # def set_truth(self, theory, zs):
    #     # setup fiducial cosmology
    #     self.truth = {}

    #     sim_cosmo = theory.fid_cosmo["cosmo"].cosmo

    #     self.truth["cosmo"] = {}
    #     self.truth["cosmo"]["ombh2"] = sim_cosmo.ombh2
    #     self.truth["cosmo"]["omch2"] = sim_cosmo.omch2
    #     self.truth["cosmo"]["As"] = sim_cosmo.InitPower.As
    #     self.truth["cosmo"]["ns"] = sim_cosmo.InitPower.ns
    #     self.truth["cosmo"]["nrun"] = sim_cosmo.InitPower.nrun
    #     self.truth["cosmo"]["H0"] = sim_cosmo.H0
    #     self.truth["cosmo"]["mnu"] = camb_cosmo.get_mnu(sim_cosmo)

    #     self.truth["linP"] = {}
    #     blob_params = ["Delta2_star", "n_star", "alpha_star"]
    #     blob = theory.fid_cosmo["cosmo"].get_linP_params()
    #     for ii in range(len(blob_params)):
    #         self.truth["linP"][blob_params[ii]] = blob[blob_params[ii]]

    #     self.truth["igm"] = {}
    #     self.truth["igm"]["label"] = self.input_sim
    #     zs = np.array(zs)
    #     self.truth["igm"]["z"] = zs
    #     self.truth["igm"]["tau_eff"] = theory.model_igm.F_model.get_tau_eff(zs)
    #     self.truth["igm"]["gamma"] = theory.model_igm.T_model.get_gamma(zs)
    #     self.truth["igm"]["sigT_kms"] = theory.model_igm.T_model.get_sigT_kms(
    #         zs
    #     )
    #     self.truth["igm"]["kF_kms"] = theory.model_igm.P_model.get_kF_kms(zs)

    #     self.truth["cont"] = {}
    #     for ii in range(2):
    #         self.truth["cont"][
    #             "ln_SiIII_" + str(ii)
    #         ] = theory.model_cont.fid_SiIII[-1 - ii][-1]
    #         self.truth["cont"][
    #             "d_SiIII_" + str(ii)
    #         ] = theory.model_cont.fid_SiIII[-1 - ii][0]
    #         self.truth["cont"][
    #             "ln_SiII_" + str(ii)
    #         ] = theory.model_cont.fid_SiII[-1 - ii][-1]
    #         self.truth["cont"][
    #             "d_SiII_" + str(ii)
    #         ] = theory.model_cont.fid_SiII[-1 - ii][0]
    #         self.truth["cont"][
    #             "ln_A_damp_" + str(ii)
    #         ] = theory.model_cont.fid_HCD[-1 - ii]
    #         self.truth["cont"]["ln_SN_" + str(ii)] = theory.model_cont.fid_SN[
    #             -1 - ii
    #         ]
    #         self.truth["cont"]["ln_AGN_" + str(ii)] = theory.model_cont.fid_AGN[
    #             -1 - ii
    #         ]

    def _load_p1d(self, theory, p1d_fname=None):
        """Interpolate MP-Gadget P1D onto the reference covariance layout.

        Parameters
        ----------
        theory : object
            Theory providing the redshift-dependent ``dkms_diMpc`` conversion.
        p1d_fname : str or path-like, optional
            Explicit DESI reference P1D product.

        Returns
        -------
        tuple
            Per-redshift P1D and wavenumber arrays in ``km / s`` and ``s / km``
            plus total/statistical covariance blocks in ``(km / s)**2`` and
            concatenated equivalents.
        """
        # figure out dataset to mimic
        if self.data_cov_label == "Chabanier2019":
            data = data_Chabanier2019.P1D_Chabanier2019(add_syst=self.add_syst)
        elif self.data_cov_label == "PD2013":
            data = data_PD2013.P1D_PD2013(add_syst=self.add_syst)
        elif self.data_cov_label == "Karacayli2022":
            data = data_Karacayli2022.P1D_Karacayli2022()
        elif self.data_cov_label.startswith("DESIY1"):
            data = data_DESIY1.P1D_DESIY1(
                data_label=self.data_cov_label, p1d_fname=p1d_fname
            )
        else:
            raise ValueError("Unknown data_cov_label", self.data_cov_label)

        # set interpolator
        z_sim = []
        k_iMpc_sim = []
        P1D_Mpc_sim = []
        for sim in self.testing_data:
            z_sim.append(sim["z"])
            # select only data within 10 Mpc
            _ = (sim["k_iMpc"] > 0) & (sim["k_iMpc"] < 10)
            k_iMpc_sim.append(sim["k_iMpc"][_])
            P1D_Mpc_sim.append(sim["P1D_Mpc"][_])
        z_sim = np.array(z_sim)
        k_iMpc_sim = np.array(k_iMpc_sim)
        P1D_Mpc_sim = np.array(P1D_Mpc_sim)

        theory.set_fid_cosmo(z_sim)

        interp = RegularGridInterpolator((z_sim, k_iMpc_sim[0]), np.log(P1D_Mpc_sim))

        zs = data.z
        k_ikms = []
        P1D_kms = []
        cov = []
        cov_stat = []
        full_zs = []
        for ii, _k_ikms in enumerate(data.k_ikms):
            dkms_diMpc = theory.fid_cosmo["cosmo"].get_dkms_dMpc(zs[ii])
            # convert Mpc to km/s
            data_k_iMpc = _k_ikms * dkms_diMpc
            # cutting scales too large for the simulation
            _ = data_k_iMpc >= k_iMpc_sim[0].min()
            P1D_Mpc = np.exp(interp((zs[ii], data_k_iMpc[_])))
            # convert Mpc to km/s
            k_ikms.append(_k_ikms[_])
            P1D_kms.append(P1D_Mpc * dkms_diMpc)
            cov.append(data.cov_P1D_kms[ii][_][:, _])
            cov_stat.append(data.cov_stat_P1D_kms[ii][_][:, _])
            full_zs.append(zs[ii] * np.ones(len(_k_ikms[_])))
        full_zs = np.concatenate(full_zs)
        full_k_ikms = np.concatenate(k_ikms)
        full_P1D_kms = np.concatenate(P1D_kms)

        # remove scales not used from cov matrix
        full_cov_kms = np.zeros((len(full_P1D_kms), len(full_P1D_kms)))
        full_cov_stat_kms = np.zeros((len(full_P1D_kms), len(full_P1D_kms)))
        for i0 in range(len(full_P1D_kms)):
            ind0 = np.argwhere(full_zs[i0] == data.full_zs)[:, 0]
            j0 = ind0[np.argmin(abs(full_k_ikms[i0] - data.full_k_ikms[ind0]))]
            for i1 in range(len(full_P1D_kms)):
                ind1 = np.argwhere(full_zs[i1] == data.full_zs)[:, 0]
                j1 = ind1[np.argmin(abs(full_k_ikms[i1] - data.full_k_ikms[ind1]))]
                full_cov_kms[i0, i1] = data.full_cov_P1D_kms[j0, j1]
                full_cov_stat_kms[i0, i1] = data.full_cov_stat_P1D_kms[j0, j1]

        return (
            zs,
            k_ikms,
            P1D_kms,
            cov,
            cov_stat,
            full_zs,
            full_P1D_kms,
            full_cov_kms,
            full_cov_stat_kms,
        )

    def _load_p1d_to_cov(self, theory, p1d_fname=None):
        """Map reference covariance sampling to native MP-Gadget redshifts.

        Parameters
        ----------
        theory : object
            Theory providing the comoving--velocity conversion.
        p1d_fname : str or path-like, optional
            Explicit DESI reference P1D product.

        Returns
        -------
        tuple
            Native simulation redshifts, P1D vectors in ``km / s``,
            wavenumbers in ``s / km``, total/statistical covariance blocks in
            ``(km / s)**2``, and concatenated equivalents.
        """
        # figure out dataset to mimic
        if self.data_cov_label == "Chabanier2019":
            data = data_Chabanier2019.P1D_Chabanier2019(add_syst=self.add_syst)
        elif self.data_cov_label == "PD2013":
            data = data_PD2013.P1D_PD2013(add_syst=self.add_syst)
        elif self.data_cov_label == "Karacayli2022":
            data = data_Karacayli2022.P1D_Karacayli2022()
        elif self.data_cov_label.startswith("DESIY1"):
            data = data_DESIY1.P1D_DESIY1(
                data_label=self.data_cov_label, p1d_fname=p1d_fname
            )
        else:
            raise ValueError("Unknown data_cov_label", self.data_cov_label)

        # get redshifts in testing simulation
        z_sim = np.array([data["z"] for data in self.testing_data])

        # unit conversion, at zmin to get lowest possible k_min_kms
        dkms_diMpc_zmin = self.dkms_diMpc[np.argmin(z_sim)]

        # Get k_min for the sim data & cut k values below that
        k_min_Mpc = self.testing_data[0]["k_iMpc"][0]
        if k_min_Mpc == 0:
            k_min_Mpc = self.testing_data[0]["k_iMpc"][1]
        k_min_kms = k_min_Mpc / dkms_diMpc_zmin

        k_ikms = []
        P1D_kms = []
        cov = []
        cov_stat = []
        zs_native = []
        zs_cov = []

        for iz in range(len(z_sim)):
            z = z_sim[iz]
            iz_data = np.argmin(np.abs(data.z - z))
            # print(z, data.z[iz_data])

            # interpolate native k to cov k
            Ncull = np.sum(data.k_ikms[iz_data] < k_min_kms)
            _k_ikms = data.k_ikms[iz_data][Ncull:]
            k_ikms.append(_k_ikms)

            # convert Mpc to km/s
            data_k_iMpc = np.array(_k_ikms) * self.dkms_diMpc[iz]

            # find testing data for this redshift
            sim_k_iMpc = self.testing_data[iz]["k_iMpc"].copy()
            sim_P1D_Mpc = self.testing_data[iz]["P1D_Mpc"].copy()

            # mask k=0 if present
            if sim_k_iMpc[0] == 0:
                sim_k_iMpc = sim_k_iMpc[1:]
                sim_P1D_Mpc = sim_P1D_Mpc[1:]

            interp_sim_Mpc = interp1d(sim_k_iMpc, sim_P1D_Mpc, "cubic")
            sim_P1D_kms = interp_sim_Mpc(data_k_iMpc) * self.dkms_diMpc[iz]

            # append redshift, p1d and covar
            zs_native.append(z)
            zs_cov.append(data.z[iz_data])
            P1D_kms.append(sim_P1D_kms)
            # # Now get covariance from the nearest z bin in data
            cov.append(data.cov_P1D_kms[iz_data][Ncull:, Ncull:])
            cov_stat.append(data.cov_stat_P1D_kms[iz_data][Ncull:, Ncull:])

        full_k_ikms = np.concatenate(k_ikms)
        full_zs_native = []
        full_zs_cov = []
        for ii in range(len(k_ikms)):
            full_zs_native.append(np.ones(len(k_ikms[ii])) * zs_native[ii])
            full_zs_cov.append(np.ones(len(k_ikms[ii])) * zs_cov[ii])
        full_zs_native = np.concatenate(full_zs_native)
        full_zs_cov = np.concatenate(full_zs_cov)
        full_P1D_kms = np.concatenate(P1D_kms)

        full_cov_kms = np.zeros((len(full_P1D_kms), len(full_P1D_kms)))
        full_cov_stat_kms = np.zeros((len(full_P1D_kms), len(full_P1D_kms)))
        for i0 in range(len(full_P1D_kms)):
            ind0 = np.argwhere(full_zs_cov[i0] == data.full_zs)[:, 0]
            j0 = ind0[np.argmin(abs(full_k_ikms[i0] - data.full_k_ikms[ind0]))]
            for i1 in range(len(full_P1D_kms)):
                ind1 = np.argwhere(full_zs_cov[i1] == data.full_zs)[:, 0]
                j1 = ind1[np.argmin(abs(full_k_ikms[i1] - data.full_k_ikms[ind1]))]
                full_cov_kms[i0, i1] = data.full_cov_P1D_kms[j0, j1]
                full_cov_stat_kms[i0, i1] = data.full_cov_stat_P1D_kms[j0, j1]

        return (
            zs_native,
            k_ikms,
            P1D_kms,
            cov,
            cov_stat,
            full_zs_native,
            full_P1D_kms,
            full_cov_kms,
            full_cov_stat_kms,
        )
