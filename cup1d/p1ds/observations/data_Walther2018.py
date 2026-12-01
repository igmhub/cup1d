import numpy as np
from scipy.linalg import block_diag
from cup1d.p1ds.base_p1d_data import BaseDataP1D
from cup1d.p1ds.smooth_p1d import smooth_measurement


class P1D_Walther2018(BaseDataP1D):
    """Load the Walther et al. (2018) observed Ly-alpha P1D product.

    Measurements and uncertainty information are mapped into the shared
    velocity-space P1D data-container interface.
    """

    def __init__(self, kmax_kms=1.0, z_min=0, z_max=10, diag_cov=True, smooth_settings=None):
        """Load the Walther et al. (2018) P1D measurement.

        Parameters
        ----------
        kmax_kms : float, default: 1
            Strict upper retained wavenumber in ``s / km``.
        z_min, z_max : float, default: 0, 10
            Inclusive redshift interval retained in the data object.
        diag_cov : bool, default: True
            Use only total diagonal errors.  Setting false reconstructs the
            published within-redshift correlation covariance.
        """

        # # optimize
        # kmax_kms = 0.2

        # read redshifts, wavenumbers, power spectra and covariance matrices
        res = read_from_file(kmax_kms, diag_cov=diag_cov, smooth_settings=smooth_settings)

        (
            zs,
            k_ikms,
            P1D_kms,
            cov,
            full_zs,
            full_P1D_kms,
            full_cov_kms,
            full_cov_stat_kms,
            P1Dsmooth_kms,
            cov_stat,
            k_ikms_min,
            k_ikms_max,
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
            full_cov_stat_kms=full_cov_stat_kms,
            P1Dsmooth_kms=P1Dsmooth_kms,
            cov_stat=cov_stat,
            k_ikms_min=k_ikms_min,
            k_ikms_max=k_ikms_max,
        )

        return


def read_from_file(kmax_kms, diag_cov=True, smooth_settings=None):
    """Read and scale-cut the Walther et al. (2018) P1D tables.

    Parameters
    ----------
    kmax_kms : float
        Strict upper wavenumber cut in ``s / km``.
    diag_cov : bool, default: True
        Construct diagonal covariance from the tabulated errors when true;
        otherwise apply the supplied correlation matrices.

    Returns
    -------
    tuple
        Per-redshift and concatenated P1D arrays in ``km / s``, covariance
        blocks in ``(km / s)**2``, smooth-P1D placeholders, and inferred
        wavenumber-bin edges in ``s / km``.
    """

    # folder storing P1D measurement
    datadir = BaseDataP1D.BASEDIR + "/Walther2018/"

    # table 5: measurement masking metals
    # table 6: measurement without masking metals
    # table 7: correlation matrix masking metals
    # table 8: correlation matrix without masking metals

    # start by reading Pk file
    p1d_file = datadir + "/table5.dat"
    # note that the file contains    k P1D(k) / pi
    zs_raw, k_ikms_raw, inkPk, inkPkstat = np.loadtxt(p1d_file, unpack=True)

    # now read correlation matrices
    corr_file = datadir + "/table7.dat"
    _ = np.loadtxt(corr_file, unpack=True)
    z_incorr = _[0]
    k_ikms_incorr = _[1]
    corr_incorr = _[2:]

    # store unique values of redshift and wavenumber
    z_unique = np.unique(zs_raw)

    # divide by wavenumber and multiply by pi to get flux power (and error)
    P1D_kms_raw = inkPk / k_ikms_raw * np.pi
    err_P1D_kms_raw = inkPkstat / k_ikms_raw * np.pi

    # smooth P1D for the emulator error, from the whole measurement (before cuts)
    P1Dsmooth_kms_raw = smooth_measurement(
        p1d_file, zs_raw, k_ikms_raw, P1D_kms_raw, err_P1D_kms_raw**2, settings=smooth_settings
    )

    zs = []
    k_ikms = []
    k_ikms_min = []
    k_ikms_max = []
    P1D_kms = []
    P1Dsmooth_kms = []
    cov = []
    cov_stat = []
    mask_raw = np.zeros(len(k_ikms_raw), dtype=bool)

    for z in z_unique:
        zs.append(z)
        mask = np.argwhere((zs_raw == z) & (k_ikms_raw < kmax_kms))[:, 0]
        mask_raw[mask] = True

        k_ikms.append(np.array(k_ikms_raw[mask]))
        dk_ikms = 0.5 * (k_ikms[-1][1:] - k_ikms[-1][:-1])
        dk_ikms = np.append(dk_ikms, dk_ikms[-1])
        k_ikms_min.append(k_ikms[-1] - dk_ikms)
        k_ikms_max.append(k_ikms[-1] + dk_ikms)

        _pk = np.array(P1D_kms_raw[mask])
        _err_Pk = np.array(err_P1D_kms_raw[mask])

        # get correlation matrix for this redshift bin
        maskz = np.argwhere(np.abs(z_incorr - z) < 0.05)[:, 0]
        k_ikms_allz = k_ikms_incorr[maskz]
        ind_k_ikms_cut = np.argwhere((k_ikms_allz < kmax_kms))[:, 0]
        corr_allz = corr_incorr[:, maskz]
        corr = corr_allz[ind_k_ikms_cut, :][:, ind_k_ikms_cut]

        if diag_cov:
            _cov = np.diag(_err_Pk**2)
        else:
            _cov = np.multiply(_err_Pk, np.multiply(corr, _err_Pk))
        _cov_stat = _cov

        _pksmooth = np.array(P1Dsmooth_kms_raw[mask])

        P1D_kms.append(_pk)
        cov.append(_cov)
        cov_stat.append(_cov_stat)
        P1Dsmooth_kms.append(_pksmooth)

    full_zs = zs_raw[mask_raw]
    full_P1D_kms = P1D_kms_raw[mask_raw]
    full_cov_kms = block_diag(*cov)
    full_cov_stat_kms = block_diag(*cov_stat)

    return (
        zs,
        k_ikms,
        P1D_kms,
        cov,
        full_zs,
        full_P1D_kms,
        full_cov_kms,
        full_cov_stat_kms,
        P1Dsmooth_kms,
        cov_stat,
        k_ikms_min,
        k_ikms_max,
    )
