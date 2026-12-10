import numpy as np

from cup1d.p1ds.synthetic.base_p1d_mock import log_cubic_spline, p1d_kms_function, simulation_p1d_at_z
from cup1d.p1ds.synthetic.base_p1d_mock import (
    BaseMockP1D,
    reference_bin_edges,
    reference_layout,
)
from cup1d.models.observation import apply_observation_model


class Nyx_P1D(BaseMockP1D):
    """Build a Nyx simulation P1D mock on an observational covariance layout."""

    def __init__(
        self,
        theory,
        testing_data,
        apply_smoothing=True,
        input_sim="nyx_central",
        data_cov_label="Chabanier2019",
        add_syst=True,
        add_noise=False,
        seed=0,
        z_min=0,
        z_max=10,
        p1d_fname=None,
        path_data=None,
        cov_data=None,
        single_fluid_ic=None,
    ):
        """Initialize a Nyx P1D mock using simulation P1D records.

        Parameters
        ----------
        theory : object
            Initialized Cup1D theory for smoothing, coordinate conversion,
            contaminants, and stored truth metadata.
        testing_data : sequence of dict
            Simulation records with ``z``, ``k_iMpc``, ``P1D_Mpc``, and
            ``dkms_diMpc`` fields.
        apply_smoothing : bool, default: True
            Apply the emulator's calibrated smoothing to the simulation P1D.
        input_sim : str, default: "nyx_central"
            Nyx simulation label saved in the truth metadata.
        data_cov_label : str, default: "Chabanier2019"
            Observational product supplying covariance and sampling grids.
        add_syst, add_noise : bool, default: True, False
            Include reference systematic errors and optionally add a correlated
            Gaussian data realization.
        seed : int, default: 0
            Seed used for a noise realization.
        z_min, z_max : float, default: 0, 10
            Inclusive output-redshift range.
        p1d_fname : str or path-like, optional
            Explicit DESI reference P1D file when required.
        path_data : str or path-like, optional
            Reserved compatibility input path.
        cov_data : BaseDataP1D, optional
            Configured reference data set (grids, covariance, bin edges);
            built from ``data_cov_label`` with reader defaults when omitted.
        """

        # covariance matrix settings
        self.cov_data = cov_data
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

        # setup P1D from mock with k values from data_cov_label
        # as well as covariance matrix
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
        ) = self._load_p1d(theory, p1d_fname=p1d_fname)

        # set theory (just to save truth)
        zs = np.array(zs)
        theory.model_igm.set_fid_igm(zs)
        theory.set_fid_cosmo(zs)

        # apply the observation model at the fiducial nuisance values, as the
        # theory does: (C_HCD C_mul IC P + C_add) C_res
        # the simulation's own mean flux (the metal terms depend on it)
        mF = self.simulation_mean_flux(zs, theory.model_igm.models["F_model"].get_mean_flux(zs))
        # one value per data redshift (fid_cosmo["dkms_diMpc"] also has z_star)
        dkms_diMpc = theory.fid_cosmo["cosmo"].get_dkms_dMpc(zs)
        # bin edges of the reference measurement (rebinning of the model)
        k_ikms_min, k_ikms_max = reference_bin_edges(self.reference, zs, k_ikms)
        # contaminants averaged over the bins, as the likelihood's model
        # single-fluid initial conditions of the simulation corrected to two-fluid
        self.single_fluid_ic = single_fluid_ic
        P1D_kms = self.observed_binned(theory, zs, k_ikms, P1D_kms, k_ikms_min, k_ikms_max,
                                       mF, dkms_diMpc)
        full_P1D_kms = np.concatenate(P1D_kms)
        # do not carry the (observed, possibly blinded) reference P1D along
        self.cov_data = None
        self.reference = None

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
            k_ikms_min=k_ikms_min,
            k_ikms_max=k_ikms_max,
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
    #     zs = np.array(zs)
    #     self.truth["igm"]["label"] = self.input_sim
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
    #         ] = theory.model_cont.fid_SiIII[-1 - ii]
    #         self.truth["cont"][
    #             "ln_SiII_" + str(ii)
    #         ] = theory.model_cont.fid_SiII[-1 - ii]
    #         self.truth["cont"][
    #             "ln_A_damp_" + str(ii)
    #         ] = theory.model_cont.fid_HCD[-1 - ii]
    #         self.truth["cont"]["ln_SN_" + str(ii)] = theory.model_cont.fid_SN[
    #             -1 - ii
    #         ]

    def _load_p1d(self, theory, p1d_fname=None):
        """Map reference covariance sampling to native Nyx simulation redshifts.

        Parameters
        ----------
        theory : object
            Theory providing the redshift-dependent comoving--velocity
            conversion.
        p1d_fname : str or path-like, optional
            Explicit DESI reference P1D file.

        Returns
        -------
        tuple
            Native Nyx redshifts, P1D vectors in ``km / s``, wavenumbers in
            ``s / km``, total/statistical covariance blocks in ``(km / s)**2``,
            and concatenated representations.
        """
        self._p1d_functions = []  # P1D interpolator per output redshift
        data = reference_layout(
            self.data_cov_label, self.cov_data, self.add_syst, p1d_fname
        )
        self.reference = data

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

            interp_sim_Mpc = log_cubic_spline(sim_k_iMpc, sim_P1D_Mpc)
            sim_P1D_kms = interp_sim_Mpc(data_k_iMpc) * self.dkms_diMpc[iz]

            # append redshift, p1d and covar
            zs_native.append(z)
            zs_cov.append(data.z[iz_data])
            P1D_kms.append(sim_P1D_kms)
            self._p1d_functions.append(p1d_kms_function(interp_sim_Mpc, sim_k_iMpc, self.dkms_diMpc[iz]))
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
