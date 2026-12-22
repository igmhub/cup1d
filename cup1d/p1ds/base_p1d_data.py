import os
import numpy as np

from cup1d.conventions import validate_p1d_contract

from cup1d.utils.utils import get_path_repo


def _drop_zbins(
    z_in,
    k_in,
    Pk_in,
    cov_in,
    z_min,
    z_max,
    full_zs=None,
    full_P1D_kms=None,
    full_cov_kms=None,
    full_cov_stat_kms=None,
    P1Dsmooth_kms=None,
    cov_stat=None,
    kmin_in=None,
    kmax_in=None,
):
    """Select a redshift interval and remove padded P1D bins.

    Parameters
    ----------
    z_in : array_like of float
        Redshift of each input P1D block.
    k_in, Pk_in : sequence of ndarray
        Per-redshift wavenumber grids in ``s / km`` and P1D measurements in
        ``km / s``.  Zero-valued trailing P1D entries are treated as padding.
    cov_in : sequence of ndarray
        Per-redshift P1D covariance blocks with shape ``(nk, nk)`` and units
        ``(km / s)**2``.
    z_min, z_max : float
        Inclusive redshift limits.
    full_zs, full_P1D_kms, full_cov_kms, full_cov_stat_kms : ndarray, optional
        Optional concatenated representation, restricted consistently with
        the selected redshift range.
    P1Dsmooth_kms : sequence of ndarray, optional
        Optional smooth P1D prediction associated with each measurement.
    cov_stat : sequence of ndarray, optional
        Optional statistical covariance blocks. When omitted, ``cov_in`` is
        used (the whole covariance counts as statistical); likewise
        ``full_cov_stat_kms`` defaults to ``full_cov_kms``.
    kmin_in, kmax_in : sequence of ndarray, optional
        Lower and upper wavenumber-bin edges.  When omitted, they are inferred
        from the spacing of each retained grid.

    Returns
    -------
    tuple
        Filtered per-redshift and concatenated P1D arrays, followed by smooth
        P1D, statistical covariance, and bin-edge arrays.  The tuple order is
        the one consumed by :class:`BaseDataP1D`.
    """

    # k_in center of the kbin
    # kmin_in starting of the kbin
    # kmax_in ending of the kbin

    # A reader without a statistical covariance: treat its whole covariance as
    # statistical (no systematic part), so error inflation and mocks still work.
    if cov_stat is None or len(cov_stat) == 0:
        cov_stat = cov_in
    if full_cov_stat_kms is None and full_cov_kms is not None:
        full_cov_stat_kms = full_cov_kms

    z_in = np.array(z_in)
    ind = np.argwhere((z_in >= z_min) & (z_in <= z_max))[:, 0]
    z_out = z_in[ind]

    k_out = []
    Pk_out = []
    cov_out = []
    cov_stat_out = []
    kmin_out = []
    kmax_out = []
    if P1Dsmooth_kms is None:
        P1Dsmooth_out = None
    else:
        P1Dsmooth_out = []
    if P1Dsmooth_kms is None:
        P1Dsmooth_out = None
    for jj in ind:
        # remove tailing zeros
        ind2 = np.argwhere(Pk_in[jj] != 0)[:, 0]
        k_out.append(k_in[jj][ind2])
        if kmin_in is not None:
            kmin_out.append(kmin_in[jj][ind2])
        else:
            kdiff = 0.5 * (k_in[jj][ind2][1] - k_in[jj][ind2][0])
            kmin_out.append(k_in[jj][ind2] - kdiff)
        if kmax_in is not None:
            kmax_out.append(kmax_in[jj][ind2])
        else:
            kdiff = 0.5 * (k_in[jj][ind2][1] - k_in[jj][ind2][0])
            kmax_out.append(k_in[jj][ind2] + kdiff)
        Pk_out.append(Pk_in[jj][ind2])
        if P1Dsmooth_kms is not None:
            P1Dsmooth_out.append(P1Dsmooth_kms[jj][ind2])
        cov_out.append(cov_in[jj][ind2, :][:, ind2])
        if cov_stat is not None:
            cov_stat_out.append(cov_stat[jj][ind2, :][:, ind2])

    if full_zs is not None:
        ind = np.argwhere((full_zs >= z_min) & (full_zs <= z_max))[:, 0]
        full_zs = full_zs[ind]
        full_P1D_kms = full_P1D_kms[ind]
        full_cov_kms = full_cov_kms[ind, :][:, ind]
        if full_cov_stat_kms is not None:
            full_cov_stat_kms = full_cov_stat_kms[ind, :][:, ind]

    return (
        z_out,
        k_out,
        Pk_out,
        cov_out,
        full_zs,
        full_P1D_kms,
        full_cov_kms,
        full_cov_stat_kms,
        P1Dsmooth_out,
        cov_stat_out,
        kmin_out,
        kmax_out,
    )


class BaseDataP1D(object):
    """Container for binned one-dimensional Lyman-alpha power measurements.

    Instances retain one wavenumber grid and covariance matrix for every
    redshift bin.  The canonical attributes use explicit units: ``k_ikms`` is
    in ``s / km``, ``P1D_kms`` in ``km / s``, and ``cov_P1D_kms`` in
    ``(km / s)**2``.  Legacy ``P1D_kms`` and ``k_ikms`` aliases remain available
    for stored analyses.
    """

    BASEDIR = os.path.join(get_path_repo("cup1d"), "data", "p1d_measurements")

    def __init__(
        self,
        z,
        _k_ikms,
        P1D_kms,
        cov_P1D_kms,
        z_min=0,
        z_max=10,
        full_zs=None,
        full_P1D_kms=None,
        full_cov_kms=None,
        full_cov_stat_kms=None,
        P1Dsmooth_kms=None,
        cov_stat=None,
        k_ikms_min=None,
        k_ikms_max=None,
        smooth_source=None,
    ):
        """Initialize a P1D data set and apply its redshift selection.

        Parameters
        ----------
        z : array_like of float
            Redshift-bin centers.
        _k_ikms : array_like or sequence of ndarray
            Wavenumber grid(s) in ``s / km``.  A common grid is expanded to
            all redshift bins; otherwise one grid per redshift is required.
        P1D_kms : sequence of ndarray
            Measured P1D values in ``km / s``.
        cov_P1D_kms : sequence of ndarray
            P1D covariance blocks in ``(km / s)**2``.
        z_min, z_max : float, default: 0, 10
            Inclusive redshift bounds retained in this instance.
        full_zs, full_P1D_kms, full_cov_kms, full_cov_stat_kms : ndarray, optional
            Optional concatenated data-vector representation and covariance.
        P1Dsmooth_kms : sequence of ndarray, optional
            Smooth P1D prediction associated with the measurement.
        cov_stat : sequence of ndarray, optional
            Statistical-only covariance blocks.
        k_ikms_min, k_ikms_max : sequence of ndarray, optional
            Lower and upper wavenumber-bin edges in ``s / km``.
        smooth_source : str or path-like, optional
            Measurement file, only for readers that pass the full measurement
            (no scale cuts). When given, ``P1Dsmooth_kms`` is computed by
            :mod:`cup1d.p1ds.smooth_p1d` and cached next to this file. Readers
            that cut scales compute it themselves before the cut and pass it
            as ``P1Dsmooth_kms``.

        Raises
        ------
        ValueError
            If a retained P1D block violates the canonical wavenumber, P1D,
            or covariance shape and unit contract.
        """

        ## if multiple z, ensure that k_ikms for each redshift
        # more than one z, and k_ikms is different for each z
        if (len(z) > 1) & (len(np.atleast_1d(_k_ikms[0])) != 1):
            k_ikms = []
            for iz in range(len(z)):
                k_ikms.append(_k_ikms[iz])
        # more than one z, and kms is the same for all z
        elif (len(z) > 1) & (len(np.atleast_1d(_k_ikms[0])) == 1):
            k_ikms = []
            for iz in range(len(z)):
                k_ikms.append(_k_ikms)
        # only one z
        else:
            k_ikms = _k_ikms

        # drop zbins below z_min and above z_max
        res = _drop_zbins(
            z,
            k_ikms,
            P1D_kms,
            cov_P1D_kms,
            z_min,
            z_max,
            full_zs=full_zs,
            full_P1D_kms=full_P1D_kms,
            full_cov_kms=full_cov_kms,
            full_cov_stat_kms=full_cov_stat_kms,
            P1Dsmooth_kms=P1Dsmooth_kms,
            cov_stat=cov_stat,
            kmin_in=k_ikms_min,
            kmax_in=k_ikms_max,
        )

        (
            self.z,
            self.k_ikms,
            self.P1D_kms,
            self.cov_P1D_kms,
            self.full_zs,
            self.full_P1D_kms,
            self.full_cov_P1D_kms,
            self.full_cov_stat_P1D_kms,
            self.P1Dsmooth_kms,
            self.cov_stat_P1D_kms,
            self.k_ikms_min,
            self.k_ikms_max,
        ) = res

        self.full_k_ikms = np.concatenate(self.k_ikms)
        if smooth_source is not None:
            from cup1d.p1ds.smooth_p1d import smooth_per_redshift

            self.P1Dsmooth_kms = smooth_per_redshift(
                smooth_source,
                self.z,
                self.k_ikms,
                self.P1D_kms,
                [np.diag(cov) for cov in self.cov_P1D_kms],
            )
        for k_ikms, P1D_kms, cov_P1D_kms in zip(
            self.k_ikms, self.P1D_kms, self.cov_P1D_kms
        ):
            validate_p1d_contract(k_ikms, P1D_kms, cov_P1D_kms)

        # decide if applying blinding
        self.apply_blinding = False
        if hasattr(self, "blinding"):
            if self.blinding is not None:
                self.apply_blinding = True

    def exclude_redshifts(self, redshifts):
        """Select data rows and their full covariance submatrix in place."""
        excluded = np.atleast_1d(redshifts)
        def select(z):
            return ~np.any(np.isclose(np.asarray(z)[:, None], excluded, rtol=0, atol=1e-6), axis=1)
        keep = select(self.z)
        if not np.any(keep):
            raise ValueError("Redshift exclusion removed every measurement")
        self.z = self.z[keep]
        for name in ("k_ikms", "P1D_kms", "cov_P1D_kms", "P1Dsmooth_kms",
                     "cov_stat_P1D_kms", "k_ikms_min", "k_ikms_max"):
            rows = getattr(self, name)
            if rows is not None:
                setattr(self, name, [row for row, retain in zip(rows, keep) if retain])
        self.full_k_ikms = np.concatenate(self.k_ikms)
        if self.full_zs is not None:
            rows = select(self.full_zs)
            self.full_zs = self.full_zs[rows]
            self.full_P1D_kms = self.full_P1D_kms[rows]
            self.full_cov_P1D_kms = self.full_cov_P1D_kms[np.ix_(rows, rows)]
            self.full_cov_stat_P1D_kms = self.full_cov_stat_P1D_kms[np.ix_(rows, rows)]

    def get_P1D_iz(self, iz):
        """Return the P1D vector at one redshift bin.

        Parameters
        ----------
        iz : int
            Index into :attr:`z`.

        Returns
        -------
        ndarray of float
            P1D values with shape ``(nk,)`` and units ``km / s``.
        """
        return self.P1D_kms[iz]

    def get_Pk_iz(self, iz):
        """Return a P1D vector through the legacy ``Pk`` API.

        Parameters
        ----------
        iz : int
            Index into :attr:`z`.

        Returns
        -------
        ndarray of float
            Alias for :meth:`get_P1D_iz` with units ``km / s``.
        """
        return self.get_P1D_iz(iz)

    def get_cov_iz(self, iz):
        """Return the P1D covariance block at one redshift bin.

        Parameters
        ----------
        iz : int
            Index into :attr:`z`.

        Returns
        -------
        ndarray of float
            Covariance matrix with shape ``(nk, nk)`` and units
            ``(km / s)**2``.
        """

        return self.cov_P1D_kms[iz]

    def plot_p1d(
        self,
        use_dimensionless=True,
        xlog=False,
        ylog=True,
        fname=None,
        cov_ext=None,
        ftsize=18,
        store_data=False,
    ):
        """Plot the measured P1D blocks and their uncertainties.

        Parameters
        ----------
        use_dimensionless : bool, default: True
            Plot dimensionless power when true.
        xlog, ylog : bool, default: False, True
            Use logarithmic axes for wavenumber and power.
        fname : str or path-like, optional
            Output filename passed to the plotting helper.
        cov_ext : sequence of ndarray, optional
            Optional external covariance to display with the data.
        ftsize : float, default: 18
            Base font size for the figure.
        store_data : bool, default: False
            Request storage of the plotted data from the helper.

        Returns
        -------
        object
            Figure or plotting payload returned by
            :func:`cup1d.postprocessing.p1d.data.plot_p1d_data`.
        """
        from cup1d.postprocessing.p1d.data import plot_p1d_data

        return plot_p1d_data(
            self.z,
            self.k_ikms,
            self.P1D_kms,
            self.cov_P1D_kms,
            use_dimensionless=use_dimensionless,
            xlog=xlog,
            ylog=ylog,
            fname=fname,
            cov_ext=cov_ext,
            ftsize=ftsize,
            store_data=store_data,
        )
