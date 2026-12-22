import numpy as np

from cup1d.p1ds.base_p1d_data import BaseDataP1D
from cup1d.p1ds.smooth_p1d import smooth_measurement


class P1D_Karacayli2022(BaseDataP1D):
    """Represent the Karacayli2022 P1D data product."""
    def __init__(self, kmax_kms=0.1, z_min=0, z_max=10, kmin_kms=None, smooth_settings=None):
        """Load the conservative Karacayli et al. (2022) P1D product.

        Parameters
        ----------
        kmax_kms : float, default: 0.1
            Strict upper wavenumber cut in ``s / km`` applied before building
            the per-redshift and full covariance representations.
        z_min, z_max : float, default: 0, 10
            Inclusive redshift interval retained in the data object.
        kmin_kms : float, optional
            Strict lower wavenumber cut in ``s / km``; None keeps every
            measured scale.
        """

        # optimize
        # kmax_kms = 0.07

        # read redshifts, wavenumbers, power spectra and covariance matrices
        res = read_from_file(kmax_kms, kmin_kms=kmin_kms, smooth_settings=smooth_settings)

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
            raw_layout,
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
        # whole measurement before cuts (synthetic data on this layout)
        self.raw_layout = raw_layout

        return


def read_from_file(kmax_kms, kmin_kms=None, smooth_settings=None):
    """Read and scale-cut the Karacayli et al. (2022) P1D measurement.

    Parameters
    ----------
    kmax_kms : float
        Strict upper wavenumber limit in ``s / km``.
    kmin_kms : float, optional
        Strict lower wavenumber limit in ``s / km``.

    Returns
    -------
    tuple
        Per-redshift and concatenated P1D vectors in ``km / s``, covariance
        blocks in ``(km / s)**2``, smooth P1D placeholders, and inferred
        wavenumber-bin edges in ``s / km``.
    """

    # folder storing P1D measurement
    datadir = BaseDataP1D.BASEDIR + "/Karacayli2022/"

    data = np.loadtxt(
        datadir + "final-conservative-p1d-karacayli_etal2021.txt",
        skiprows=1,
        usecols=(1, 2, 3, 4),
        delimiter="|",
    )
    zs_raw = data[:, 0]
    z_unique = np.unique(zs_raw)
    k_ikms_raw = data[:, 1]
    P1D_kms_raw = data[:, 2]

    cov_raw = np.loadtxt(
        datadir + "final-conservative-covariance-karacayli_etal2021.txt",
    )
    cov_stat_raw = cov_raw

    # smooth P1D for the emulator error, from the whole measurement (before cuts)
    P1Dsmooth_kms_raw = smooth_measurement(
        datadir + "final-conservative-p1d-karacayli_etal2021.txt",
        zs_raw,
        k_ikms_raw,
        P1D_kms_raw,
        np.diag(cov_raw),
        settings=smooth_settings,
    )

    # Four linear bins followed by bins of width 0.1 dex (Karaçaylı+22).
    edges = np.r_[0.0022 * np.arange(4), 0.0088 * 10**(0.1 * np.arange(18))]
    centers = (edges[:-1] + edges[1:]) / 2
    bins = np.argmin(np.abs(k_ikms_raw[:, None] - centers), axis=1)
    if not np.allclose(k_ikms_raw, centers[bins], rtol=5e-6, atol=1e-8):
        raise ValueError("Unexpected Karaçaylı 2022 bin centers")
    k_min_raw, k_max_raw = edges[bins], edges[bins + 1]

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
        keep = (zs_raw == z) & (k_ikms_raw < kmax_kms)
        if kmin_kms is not None:
            keep &= k_ikms_raw > kmin_kms
        mask = np.argwhere(keep)[:, 0]
        mask_raw[mask] = True
        # np.ix_: exact for any mask, also a non-contiguous one
        slice_cov = np.ix_(mask, mask)

        k_ikms.append(np.array(k_ikms_raw[mask]))
        k_ikms_min.append(k_min_raw[mask])
        k_ikms_max.append(k_max_raw[mask])

        _pk = np.array(P1D_kms_raw[mask])
        _cov = np.array(cov_raw[slice_cov])
        _cov_stat = np.array(cov_stat_raw[slice_cov])

        _pksmooth = np.array(P1Dsmooth_kms_raw[mask])

        P1D_kms.append(_pk)
        cov.append(_cov)
        cov_stat.append(_cov_stat)
        P1Dsmooth_kms.append(_pksmooth)

    full_zs = zs_raw[mask_raw]
    full_P1D_kms = P1D_kms_raw[mask_raw]
    full_cov_kms = cov_raw[mask_raw, :][:, mask_raw]
    full_cov_stat_kms = cov_stat_raw[mask_raw, :][:, mask_raw]

    # the whole measurement, for synthetic data on this layout. The conservative
    # covariance has no statistical/systematic split nor noise power: all of it is
    # treated as statistical with zero noise power (scales with the P1D).
    zero = np.zeros_like(cov_raw)
    raw_layout = dict(
        z=np.asarray(zs_raw, dtype=float), k=np.asarray(k_ikms_raw, dtype=float),
        k_min=k_min_raw, k_max=k_max_raw, P=np.asarray(P1D_kms_raw, dtype=float),
        P_smooth=np.asarray(P1Dsmooth_kms_raw, dtype=float), P_noise=np.zeros_like(P1D_kms_raw),
        cov=cov_raw, cov_stat=cov_stat_raw, cov_syst_mult=zero, cov_syst_add=zero,
        usable=np.isfinite(P1D_kms_raw) & (np.diag(cov_raw) > 0),
    )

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
        raw_layout,
    )
