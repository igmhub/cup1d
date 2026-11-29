import numpy as np
from cup1d.p1ds.base_p1d_data import BaseDataP1D


class P1D_Chabanier2019(BaseDataP1D):
    """Load the Chabanier et al. (2019) observed Ly-alpha P1D product.

    The reader converts the distributed tabulation and covariance into the
    common :class:`BaseDataP1D` redshift-bin representation.
    """

    def __init__(self, z_min=0, z_max=10, add_syst=True):
        """Load the Chabanier et al. (2019) P1D measurement.

        Parameters
        ----------
        z_min, z_max : float, default: 0, 10
            Inclusive redshift range retained from the published data.
        add_syst : bool, default: True
            Add the eight tabulated systematic-error components in quadrature
            to the statistical diagonal before reconstructing each covariance.
        """

        # folder storing P1D measurements
        # datadir = BaseDataP1D.BASEDIR + "/Chabanier2019/"

        # read redshifts, wavenumbers, power spectra and covariance matrices
        res = read_from_file(add_syst=add_syst)
        (
            zs,
            k_ikms,
            P1D_kms,
            cov,
            full_zs,
            full_P1D_kms,
            full_cov_kms,
            blinding,
        ) = res

        super().__init__(
            zs,
            k_ikms,
            P1D_kms,
            cov,
            z_min=z_min,
            z_max=z_max,
            full_zs=full_zs,
            full_P1D_kms=full_P1D_kms,
            full_cov_kms=full_cov_kms,
            smooth_source=BaseDataP1D.BASEDIR + "/Chabanier2019/Pk1D_data.dat",
        )

        return


def read_from_file(
    datadir=BaseDataP1D.BASEDIR + "/Chabanier2019/",
    add_syst=True,
    blinding=False,
):
    """Read Chabanier et al. (2019) P1D tables and reconstruct covariance.

    Parameters
    ----------
    datadir : str or path-like
        Directory containing ``Pk1D_data.dat``, ``Pk1D_syst.dat``, and
        ``Pk1D_cor.dat``.
    add_syst : bool, default: True
        Include tabulated systematic variances in the covariance diagonal.
    blinding : bool or str, optional
        Blinding metadata returned unchanged for compatibility with readers
        exposing a blind label.

    Returns
    -------
    tuple
        Per-redshift P1D vectors in ``km / s`` and wavenumber grids in
        ``s / km``, their covariance blocks in ``(km / s)**2``, concatenated
        equivalents, and the supplied blinding metadata.
    """

    # start by reading Pk file
    p1d_file = datadir + "/Pk1D_data.dat"
    zs_raw, k_ikms_raw, P1D_kms_raw, diag_cov_raw, _, _ = np.loadtxt(
        p1d_file, unpack=True
    )

    # if asked to, add systematic variance
    if add_syst:
        # read file with systematic uncertainties
        syst_file = datadir + "Pk1D_syst.dat"
        insyst = np.loadtxt(syst_file, unpack=True)
        # add in quadrature 8 different systematics
        syst_var = np.sum(insyst**2, axis=0)
        diag_cov_raw += syst_var

    # now read correlation matrices
    corr_file = datadir + "Pk1D_cor.dat"
    incorr = np.loadtxt(corr_file, unpack=True)

    z_unique = np.unique(zs_raw)
    mask_raw = np.zeros(len(k_ikms_raw), dtype=bool)

    zs = []
    k_ikms = []
    P1D_kms = []
    cov = []
    for z in z_unique:
        zs.append(z)
        mask = np.argwhere(
            (zs_raw == z) & (diag_cov_raw > 0) & np.isfinite(P1D_kms_raw)
        )[:, 0]
        mask_raw[mask] = True

        # slice_cov = slice(mask[0], mask[-1] + 1)
        k_ikms.append(np.array(k_ikms_raw[mask]))
        P1D_kms.append(np.array(P1D_kms_raw[mask]))

        sigma = np.sqrt(diag_cov_raw[mask])
        zcov = np.multiply(incorr[:, mask], np.outer(sigma, sigma))
        cov.append(zcov)

    full_zs = zs_raw[mask_raw]
    full_P1D_kms = P1D_kms_raw[mask_raw]
    full_cov_kms = np.zeros((full_zs.shape[0], full_zs.shape[0]))
    Nz = z_unique.shape[0]
    Nk = np.unique(k_ikms_raw).shape[0]
    for ii in range(Nz):
        slice_cov = slice(ii * Nk, (ii + 1) * Nk)
        full_cov_kms[slice_cov, slice_cov] = cov[ii]

    return zs, k_ikms, P1D_kms, cov, full_zs, full_P1D_kms, full_cov_kms, blinding
