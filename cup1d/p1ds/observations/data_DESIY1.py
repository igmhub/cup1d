import os
from astropy.io import fits
import numpy as np

from cup1d.constants import DESI_PIXEL_WIDTH_A, LYA_WAVELENGTH_A, SPEED_OF_LIGHT_KMS
from cup1d.p1ds.base_p1d_data import BaseDataP1D
from cup1d.p1ds.smooth_p1d import smooth_measurement
from cup1d.utils.utils import get_path_repo
from cup1d.utils.warn_once import warn_once

# scale cuts applied when the configuration leaves kmin_ikms and
# kmax_nyquist_fraction null (DESI DR1 P1D, Karacayli et al. 2025)
DEFAULT_KMIN_IKMS = 1e-3
DEFAULT_KMAX_NYQUIST_FRACTION = 0.5


def set_p1d_filename(data_label="QMLE3"):
    """Resolve a DESI DR1 P1D label to its distributed FITS product.

    Parameters
    ----------
    data_label : str, default: "QMLE3"
        Label ending in ``QMLE3``, ``QMLE``, ``FFT_dir``, or ``FFT3_dir``.

    Returns
    -------
    str
        Absolute path to the matching velocity-space P1D FITS file.

    Raises
    ------
    ValueError
        If the label does not identify a supported DESI DR1 estimator.
    """

    path_data = os.path.join(get_path_repo("cup1d"), "data", "p1d_measurements")

    if data_label.endswith("QMLE3"):
        p1d_fname = os.path.join(
            path_data,
            "Karacayli2025",
            "desi_y1_snr3_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits",
        )
    elif data_label.endswith("QMLE"):
        p1d_fname = os.path.join(
            path_data,
            "Karacayli2025",
            "desi_y1_baseline_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits",
        )
    elif data_label.endswith("FFT_dir"):
        p1d_fname = os.path.join(
            path_data,
            "Ravoux2025",
            "p1d_fft_y1_measurement_kms_v8_directmetalsubtraction.fits",
        )
    elif data_label.endswith("FFT3_dir"):
        p1d_fname = os.path.join(
            path_data,
            "Ravoux2025",
            "p1d_fft_y1_measurement_kms_v8_nocrossexp_snr3noweights_directmetalsubtraction.fits",
        )
    else:
        raise ValueError("data_label " + data_label + " not implemented for DESI_DR1")
    return p1d_fname


def compute_cov(syst, type_measurement="QMLE", type_analysis="red", split=False):
    """Build the systematic covariance selected for a DESI P1D analysis.

    Parameters
    ----------
    syst : FITS record array
        Systematic-error table containing ``Z`` and estimator-specific error
        columns.  Each error column is in the same units as P1D, ``km / s``.
    type_measurement : {"QMLE", "FFT"}, default: "QMLE"
        P1D estimator that determines the available systematic components.
    type_analysis : {"fid", "red", "red_diag", "xred"}, default: "red"
        Systematic model: fully correlated, reduced, reduced with selected
        components moved to the covariance diagonal, or extended-reduced.

    split : bool, default: False
        Return the multiplicative and additive (``*_ADD`` columns) parts
        separately: the first scales with the P1D, the second does not
        (covariance of synthetic data scaled to their signal).

    Returns
    -------
    ndarray or tuple or None
        Systematic covariance with shape ``(ndata, ndata)`` and units
        ``(km / s)**2`` (with ``split``: its multiplicative and additive
        parts); None for an unsupported measurement type.
    """
    diag = type_analysis == "red_diag"
    if diag:
        type_analysis = "red"
    if type_measurement == "QMLE":
        sys_labels = [
            "E_DLA_COMPLETENESS",
            "E_BAL_COMPLETENESS",
            "E_RESOLUTION",
            "E_CONTINUUM",
            "E_CONTINUUM_ADD",
            "E_NOISE_SCALE",
            "E_NOISE_ADD",
        ]

        if type_analysis == "fid":
            sys_labels_corr = [
                "E_DLA_COMPLETENESS",
                "E_BAL_COMPLETENESS",
                "E_RESOLUTION",
                "E_CONTINUUM",
                "E_NOISE_SCALE",
            ]
            sys_labels_ucorr = [
                "E_NOISE_ADD",
                "E_CONTINUUM_ADD",
            ]
        elif type_analysis == "red":
            if diag:
                sys_labels_corr = [
                    # "E_DLA_COMPLETENESS",
                    # "E_BAL_COMPLETENESS",
                    # "E_RESOLUTION",
                    # "E_CONTINUUM",
                    # "E_NOISE_SCALE",
                ]
                sys_labels_ucorr = [
                    "E_BAL_COMPLETENESS",
                    "E_CONTINUUM",
                    "E_NOISE_SCALE",
                    "E_NOISE_ADD",
                    "E_CONTINUUM_ADD",
                ]
            else:
                sys_labels_corr = [
                    # "E_DLA_COMPLETENESS",
                    "E_BAL_COMPLETENESS",
                    # "E_RESOLUTION",
                    "E_CONTINUUM",
                    "E_NOISE_SCALE",
                ]
                sys_labels_ucorr = [
                    "E_NOISE_ADD",
                    "E_CONTINUUM_ADD",
                ]
        elif type_analysis == "xred":
            sys_labels_corr = [
                # "E_DLA_COMPLETENESS",
                # "E_BAL_COMPLETENESS",
                "E_RESOLUTION",
                "E_CONTINUUM",
                # "E_NOISE_SCALE",
            ]
            sys_labels_ucorr = [
                # "E_NOISE_ADD",
                "E_CONTINUUM_ADD",
            ]
    elif type_measurement == "FFT":
        sys_labels = [
            "E_PSF",
            "E_RESOLUTION",
            "E_SIDE_BAND",
            "E_LINES",
            "E_DLA",
            "E_BAL",
            "E_CONTINUUM",
            "E_DLA_COMPLETENESS",
            "E_BAL_COMPLETENESS",
        ]
        if type_analysis == "fid":
            sys_labels_corr = [
                "E_PSF",
                "E_RESOLUTION",
                "E_SIDE_BAND",
                "E_LINES",
                "E_DLA",
                "E_BAL",
                "E_CONTINUUM",
                "E_DLA_COMPLETENESS",
                "E_BAL_COMPLETENESS",
            ]
            sys_labels_ucorr = []
        elif (type_analysis == "red") | (type_analysis == "xred"):
            if diag:
                sys_labels_corr = [
                    # "E_PSF",
                    # # "E_RESOLUTION",
                    # "E_SIDE_BAND",
                    # "E_LINES",
                    # "E_DLA",
                    # "E_BAL",
                    # "E_CONTINUUM",
                    # # "E_DLA_COMPLETENESS",
                    # "E_BAL_COMPLETENESS",
                ]
                sys_labels_ucorr = [
                    "E_PSF",
                    "E_SIDE_BAND",
                    "E_LINES",
                    "E_DLA",
                    "E_BAL",
                    "E_CONTINUUM",
                    "E_BAL_COMPLETENESS",
                ]
            else:
                sys_labels_corr = [
                    "E_PSF",
                    # "E_RESOLUTION",
                    "E_SIDE_BAND",
                    "E_LINES",
                    "E_DLA",
                    "E_BAL",
                    "E_CONTINUUM",
                    # "E_DLA_COMPLETENESS",
                    "E_BAL_COMPLETENESS",
                ]
                sys_labels_ucorr = [
                    # "E_LINES",
                    # "E_SIDE_BAND",
                ]
    else:
        return None

    zz_unique = np.unique(syst["Z"])
    nelem = syst[sys_labels[0]].shape[0]
    # one matrix unless split (the same summation order as before for the data)
    cov_mult = np.zeros((nelem, nelem))
    cov_add = np.zeros((nelem, nelem)) if split else cov_mult
    ind_diag = np.diag_indices_from(cov_mult)
    for lab in sys_labels:
        if lab not in syst.dtype.names:
            warn_once(f"systematic {lab} not in {type_measurement} file", key=("syst", lab))
            continue
        cov = cov_add if lab.endswith("_ADD") else cov_mult
        if lab in sys_labels_ucorr:
            cov[ind_diag] += syst[lab] ** 2
        elif lab in sys_labels_corr:
            for z in zz_unique:
                ind = np.argwhere(syst["Z"] == z)[:, 0]
                cov[:, slice(ind[0], ind[-1] + 1)][
                    slice(ind[0], ind[-1] + 1), :
                ] += np.outer(syst[lab][ind], syst[lab][ind])
    if split:
        return cov_mult, cov_add
    return cov_mult


class P1D_DESIY1(BaseDataP1D):
    """Represent the DESIY1 P1D data product."""
    def __init__(
        self,
        data_label=None,
        z_min=0.0,
        z_max=10.0,
        cov_syst_type="red",
        p1d_fname=None,
        cov_fname=None,
        data_bias=1.0,
        kmin_ikms=None,
        kmax_ikms=None,
        kmax_nyquist_fraction=None,
        pixel_width_A=DESI_PIXEL_WIDTH_A,
        max_cov=1e3,
        smooth_settings=None,
    ):
        """Load a DESI DR1 velocity-space P1D measurement.

        Parameters
        ----------
        data_label : str, optional
            DESI estimator label used to choose the default FITS product.
        z_min, z_max : float, default: 0, 10
            Inclusive redshift interval retained after reading.
        cov_syst_type : {"fid", "red", "red_diag", "xred"}, default: "red"
            Prescription used to combine systematic covariance components.
        p1d_fname, cov_fname : str or path-like, optional
            Measurement and covariance FITS files.  ``cov_fname`` defaults to
            the measurement file; ``"default"`` selects the standard file of
            ``data_label`` (a measurement variation with the baseline errors).
        data_bias : float, default: 1
            Multiplicative correction applied to P1D and consistently squared
            in the statistical covariance.
        kmin_ikms : float, optional
            Strict lower wavenumber cut in s/km; None keeps the default
            ``DEFAULT_KMIN_IKMS`` (1e-3 s/km).
        kmax_ikms : float, optional
            Strict upper wavenumber cut in s/km, applied together with the
            Nyquist rule (the stricter one wins); None applies only the
            Nyquist rule.
        kmax_nyquist_fraction : float, optional
            Fraction of the redshift-dependent Nyquist wavenumber
            ``pi / dv(z)`` retained; None keeps the default
            ``DEFAULT_KMAX_NYQUIST_FRACTION`` (0.5).
        pixel_width_A : float, default: 0.8
            Wavelength pixel width of the DESI spectra in Angstrom, which sets
            ``dv(z)`` (:data:`cup1d.constants.DESI_PIXEL_WIDTH_A`).
        max_cov : float, default: 1e3
            Bins whose diagonal covariance is not below it are dropped
            (unmeasured bins; YAML ``reader_scale_cuts.DESIY1.max_cov``).
        smooth_settings : mapping, optional
            Settings of the smooth P1D (YAML ``smooth_p1d``).
        """

        if p1d_fname is None:
            p1d_fname = set_p1d_filename(data_label=data_label)
        else:
            print("Reading P1D measurements from", p1d_fname)

        if cov_fname == "default":
            cov_fname = set_p1d_filename(data_label=data_label)

        # read redshifts, wavenumbers, power spectra and covariance matrices
        res = read_from_file(
            p1d_fname=p1d_fname,
            cov_fname=cov_fname,
            cov_syst_type=cov_syst_type,
            data_bias=data_bias,
            kmin=DEFAULT_KMIN_IKMS if kmin_ikms is None else kmin_ikms,
            nknyq=(DEFAULT_KMAX_NYQUIST_FRACTION if kmax_nyquist_fraction is None
                   else kmax_nyquist_fraction),
            kmax=kmax_ikms,
            pixel_width_A=pixel_width_A,
            max_cov=max_cov,
            smooth_settings=smooth_settings,
        )
        (
            zs,
            k_ikms,
            P1D_kms,
            cov,
            full_zs,
            full_P1D_kms,
            full_cov_kms,
            full_cov_stat_kms,
            self.blinding,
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


def read_from_file(
    p1d_fname=None,
    cov_fname=None,
    kmin=1e-3,
    nknyq=0.5,
    max_cov=1e3,
    cov_syst_type="red",
    data_bias=1.0,
    kmax=None,
    pixel_width_A=DESI_PIXEL_WIDTH_A,
    smooth_settings=None,
):
    """Read and quality-filter a DESI DR1 P1D FITS data product.

    Parameters
    ----------
    p1d_fname : str or path-like
        P1D measurement FITS file with a velocity-units ``P1D_BLIND`` table.
    cov_fname : str or path-like, optional
        FITS file supplying covariance and systematics extensions.  Defaults
        to ``p1d_fname``.
    kmin : float, default: 1e-3
        Strict lower wavenumber cut in ``s / km``.
    nknyq : float, default: 0.5
        Fraction of the redshift-dependent Nyquist wavenumber retained.
    max_cov : float, default: 1e3
        Strict upper cut on retained covariance diagonal values in
        ``(km / s)**2``.
    cov_syst_type : str, optional
        Systematic model forwarded to :func:`compute_cov`.
    data_bias : float, default: 1
        Multiplicative P1D correction; covariance scales as its square.
    kmax : float, optional
        Strict upper wavenumber cut in ``s / km`` applied in addition to the
        Nyquist rule; None applies only the Nyquist rule.
    pixel_width_A : float, default: 0.8
        Wavelength pixel width in Angstrom defining the Nyquist wavenumber
        ``pi / dv(z)``, ``dv = c * pixel_width_A / lambda_Lya / (1 + z)``.

    Returns
    -------
    tuple
        Per-redshift and concatenated P1D arrays, total and statistical
        covariance in ``(km / s)**2``, blinding metadata, smooth P1D vectors,
        and wavenumber-bin edges in ``s / km``.

    Raises
    ------
    ValueError
        If a required FITS file or extension is unavailable, the data are not
        in velocity units, or the estimator cannot be inferred from the file.
    """

    # we correct both the stat cov matrix and p1d for data bias

    # folder storing P1D measurement
    try:
        hdu = fits.open(p1d_fname)
    except OSError as error:
        raise ValueError(f"Cannot read {p1d_fname}") from error

    # folder storing P1D cov measurement, typically in the P1D measurement file
    if cov_fname is not None:
        try:
            hdu_cov = fits.open(cov_fname)
        except OSError as error:
            raise ValueError(f"Cannot read {cov_fname}") from error
    else:
        hdu_cov = hdu

    if "fft" in p1d_fname:
        type_measurement = "FFT"
    elif "qmle" in p1d_fname:
        type_measurement = "QMLE"
    else:
        raise ValueError("Cannot find type_measurement in: ", p1d_fname)

    dict_with_keys = {}
    for ii in range(len(hdu)):
        if "EXTNAME" in hdu[ii].header:
            dict_with_keys[hdu[ii].header["EXTNAME"]] = ii

    if "P1D_BLIND" not in dict_with_keys:
        raise ValueError("Cannot find P1D_BLIND in: ", p1d_fname)

    iuse = dict_with_keys["P1D_BLIND"]
    if "VELUNITS" in hdu[iuse].header:
        if hdu[iuse].header["VELUNITS"] == False:
            raise ValueError("Not velocity units in: ", p1d_fname)

    blinding = None
    if "BLINDING" in hdu[iuse].header:
        if hdu[iuse].header["BLINDING"] is not None:
            blinding = hdu[iuse].header["BLINDING"]
    elif "EXTNAME" in hdu[iuse].header:
        if hdu[iuse].header["EXTNAME"] == "P1D_BLIND":
            blinding = True

    cov_stat_raw = hdu_cov[dict_with_keys["COVARIANCE_STAT"]].data.copy() * data_bias**2
    cov_syst_raw = compute_cov(
        hdu_cov[dict_with_keys["SYSTEMATICS"]].data,
        type_measurement=type_measurement,
        type_analysis=cov_syst_type,
    )
    # multiplicative and additive parts (synthetic data scaled to their signal)
    cov_syst_mult_raw, cov_syst_add_raw = compute_cov(
        hdu_cov[dict_with_keys["SYSTEMATICS"]].data,
        type_measurement=type_measurement,
        type_analysis=cov_syst_type,
        split=True,
    )
    # data_bias rescales the measurement: every error scales with it, so the
    # relative statistical and systematic errors are unchanged
    cov_syst_raw = cov_syst_raw * data_bias**2
    cov_syst_mult_raw = cov_syst_mult_raw * data_bias**2
    cov_syst_add_raw = cov_syst_add_raw * data_bias**2
    cov_raw = cov_stat_raw + cov_syst_raw

    zs_raw = hdu[iuse].data["Z"]
    k_ikms_raw = hdu[iuse].data["K"]
    k_ikms_min_raw = hdu[iuse].data["K1"]
    k_ikms_max_raw = hdu[iuse].data["K2"]
    P1D_kms_raw = hdu[iuse].data["PLYA"] * data_bias
    diag_cov_raw = np.diag(cov_raw)

    # smooth P1D for the emulator error, from the whole measurement (before cuts)
    P1Dsmooth_kms_raw = smooth_measurement(
        p1d_fname, zs_raw, k_ikms_raw, P1D_kms_raw, diag_cov_raw, settings=smooth_settings
    )

    z_unique = np.unique(zs_raw)
    mask_raw = np.zeros(len(k_ikms_raw), dtype=bool)

    zs = []
    k_ikms = []
    k_ikms_min = []
    k_ikms_max = []
    P1D_kms = []
    P1Dsmooth_kms = []
    cov = []
    cov_stat = []
    for z in z_unique:
        dv = SPEED_OF_LIGHT_KMS * pixel_width_A / LYA_WAVELENGTH_A / (1 + z)
        k_nyq = np.pi / dv
        k_cut = k_nyq * nknyq if kmax is None else min(k_nyq * nknyq, kmax)
        zs.append(z)
        mask = np.argwhere(
            (zs_raw == z)
            & (diag_cov_raw > 0)
            & (diag_cov_raw < max_cov)
            & np.isfinite(P1D_kms_raw)
            & np.isfinite(diag_cov_raw)
            & (k_ikms_raw > kmin)
            & (k_ikms_raw < k_cut)
        )[:, 0]
        mask_raw[mask] = True

        # np.ix_: exact for any mask, also a non-contiguous one
        block = np.ix_(mask, mask)
        k_ikms.append(np.array(k_ikms_raw[mask]))
        k_ikms_min.append(np.array(k_ikms_min_raw[mask]))
        k_ikms_max.append(np.array(k_ikms_max_raw[mask]))

        # add emulator error
        _pk = np.array(P1D_kms_raw[mask])
        _cov = np.array(cov_raw[block])
        _cov_stat = np.array(cov_stat_raw[block])

        _pksmooth = np.array(P1Dsmooth_kms_raw[mask])

        P1D_kms.append(_pk)
        cov.append(_cov)
        cov_stat.append(_cov_stat)
        P1Dsmooth_kms.append(_pksmooth)

    full_zs = zs_raw[mask_raw]
    full_P1D_kms = P1D_kms_raw[mask_raw]
    full_cov_kms = cov_raw[mask_raw, :][:, mask_raw]
    full_cov_stat_kms = cov_stat_raw[mask_raw, :][:, mask_raw]

    # the whole measurement, for synthetic data on this layout (covariance scaled
    # to their signal, spline of the emulator error over the same scales)
    names = hdu[iuse].data.columns.names
    p_noise = hdu[iuse].data["PNOISE"] * data_bias if "PNOISE" in names else np.zeros_like(P1D_kms_raw)
    raw_layout = dict(
        z=np.asarray(zs_raw, dtype=float), k=np.asarray(k_ikms_raw, dtype=float),
        k_min=np.asarray(k_ikms_min_raw, dtype=float), k_max=np.asarray(k_ikms_max_raw, dtype=float),
        P=np.asarray(P1D_kms_raw, dtype=float), P_smooth=np.asarray(P1Dsmooth_kms_raw, dtype=float),
        P_noise=np.asarray(p_noise, dtype=float), cov=cov_raw, cov_stat=cov_stat_raw,
        cov_syst_mult=cov_syst_mult_raw, cov_syst_add=cov_syst_add_raw,
        usable=(diag_cov_raw > 0) & (diag_cov_raw < max_cov) & np.isfinite(P1D_kms_raw)
        & np.isfinite(diag_cov_raw),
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
        blinding,
        P1Dsmooth_kms,
        cov_stat,
        k_ikms_min,
        k_ikms_max,
        raw_layout,
    )
