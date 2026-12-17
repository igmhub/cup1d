"""Class to generate a mock P1D from another P1D object and an emulator"""

import numpy as np
from cup1d.p1ds.synthetic.base_p1d_mock import BaseMockP1D, reference_layout
from cup1d.utils.rebinning import K_REBIN_MARGIN, Rebinning


class Forecast_P1D(BaseMockP1D):
    """Mock P1D data with an observed survey's grids and covariance structure.

    The class loads a reference data product for its redshift, wavenumber, and
    covariance blocks, then replaces its P1D central values with a prediction
    from the supplied theory.
    """

    def __init__(
        self,
        theory,
        data_label="Chabanier2019",
        z_min=0,
        z_max=10,
        add_noise=False,
        seed=0,
        reference=None,
        k_rebin_factor=1,
        n_k_emu=None,
        k_rebin_margin=K_REBIN_MARGIN,
        synthetic_options=None,
    ):
        """Build a forecast from a theory prediction and reference data layout.

        Parameters
        ----------
        theory : object
            Initialized Cup1D theory object used to evaluate the fiducial P1D.
        data_label : str, default: "Chabanier2019"
            Reference observational layout: ``"Chabanier2019"``,
            ``"Karacayli2022"`` or a DESI Y1 label.
        z_min, z_max : float, default: 0, 10
            Inclusive redshift interval retained in the forecast.
        add_noise : bool, default: False
            Add one Gaussian realization drawn from the reference covariance.
        seed : int, default: 0
            Random seed used when ``add_noise`` is true.
        reference : BaseDataP1D, optional
            Configured reference data set (e.g. from
            :func:`cup1d.p1ds.factory.set_p1d`, with the analysis scale cuts).
            Its grids, bin edges and covariance are copied. Built from
            ``data_label`` with reader defaults when omitted.
        k_rebin_factor : int, default: 1
            One evaluates the theory at the bin centres. Larger values average
            it over the reference bins on a fine grid
            (:class:`cup1d.utils.rebinning.Rebinning`), as the likelihood
            does, so that the noiseless forecast is the likelihood model at
            the truth.
        n_k_emu : int, optional
            Emulator grid of the rebinning (YAML ``n_k_emu``).
        k_rebin_margin : float, default: 0.05
            Fine-grid margin of the rebinning (YAML ``k_rebin_margin``).
        synthetic_options : mapping, optional
            Options of :class:`BaseMockP1D`: ``cov_scaling``, ``emu_cov_p1d``,
            ``smooth_settings``.

        Raises
        ------
        ValueError
            If ``data_label`` is unsupported.
        """

        # load covariance from data file
        self.data_label = data_label
        data_from_obs = reference_layout(data_label, reference)

        # evaluate theory at k_ikms, for all redshifts. get P1D_kms from emulator
        zs = np.array(data_from_obs.z)
        theory.model_igm.set_fid_igm(zs)
        theory.set_fid_cosmo(zs)
        # the Lyman-alpha-only P1D (emulator output, before contaminants and
        # resolution) scales the emulator covariance
        if k_rebin_factor == 1:
            P1D_kms, terms = theory.get_p1d_kms(zs, data_from_obs.k_ikms, return_blob=False,
                                                return_contaminants=True)
            lya_kms = [np.asarray(term["p1d_emu_kms"], dtype=float) for term in terms]
        else:
            # average the model over the reference bins, as the likelihood
            rebin = Rebinning(
                {data_label: data_from_obs},
                k_rebin_factor=k_rebin_factor,
                n_k_emu=n_k_emu,
                k_rebin_margin=k_rebin_margin,
            )
            fine, terms = theory.get_p1d_kms(
                zs,
                rebin.k_ikms[data_label],
                return_blob=False,
                k_ikms_emu=rebin.k_ikms_emu[data_label],
                return_contaminants=True,
            )
            P1D_kms = rebin.rebinning(data_label, fine)
            lya_kms = rebin.rebinning(data_label, [term["p1d_emu_kms"] for term in terms])
        full_P1D_kms = np.concatenate([np.asarray(p, dtype=float) for p in P1D_kms])

        super().__init__(
            zs=data_from_obs.z,
            k_ikms=data_from_obs.k_ikms,
            P1D_kms=P1D_kms,
            cov_P1D_kms=data_from_obs.cov_P1D_kms,
            cov_stat=data_from_obs.cov_stat_P1D_kms,
            add_noise=add_noise,
            seed=seed,
            z_min=z_min,
            z_max=z_max,
            full_zs=data_from_obs.full_zs,
            full_P1D_kms=full_P1D_kms,
            full_cov_kms=data_from_obs.full_cov_P1D_kms,
            full_cov_stat_kms=data_from_obs.full_cov_stat_P1D_kms,
            theory=theory,
            k_ikms_min=data_from_obs.k_ikms_min,
            k_ikms_max=data_from_obs.k_ikms_max,
            P1Dsmooth_kms=[np.asarray(p, dtype=float) for p in lya_kms],
            reference=data_from_obs,
            **(synthetic_options or {}),
        )

    def _synthetic_z_range(self):
        """Any redshift: the theory evaluates the forecast everywhere."""
        return -np.inf, np.inf

    def _observed_on_rows(self, theory, z_rows, k_min_rows, k_max_rows, n_fine=32):
        """Theory at the truth (contaminants and resolution included) averaged over arbitrary bins."""
        out = np.empty(len(z_rows))
        u = (np.arange(n_fine) + 0.5) / n_fine
        zs = np.unique(z_rows)
        theory.model_igm.set_fid_igm(zs)
        theory.set_fid_cosmo(zs)
        sel = [np.flatnonzero(z_rows == z) for z in zs]
        fine = [(k_min_rows[s][:, None] + u[None, :] * (k_max_rows[s] - k_min_rows[s])[:, None]).ravel()
                for s in sel]
        P1D_kms = theory.get_p1d_kms(zs, fine, return_blob=False)
        for s, p in zip(sel, P1D_kms):
            out[s] = np.asarray(p, dtype=float).reshape(len(s), n_fine).mean(axis=1)
        return out
