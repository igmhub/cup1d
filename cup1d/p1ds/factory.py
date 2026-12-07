from cup1d.utils.warn_once import warn_once
from cup1d.p1ds.synthetic import (
    data_gadget,
    data_nyx,
    data_accel2,
)

from cup1d.p1ds.synthetic import forecast

from cup1d.p1ds.observations import (
    data_Walther2018,
    data_Chabanier2019,
    data_Karacayli2022,
    data_Ravoux2023,
    data_Karacayli2024,
    data_DESIY1,
)

from cup1d.emulator.archive import set_archive

# Nyx archive release read for Nyx, ACCEL2 and Sherwood simulation mocks (the
# training set of lace_nyx); its nyx_seed is the fiducial (nyx_central)
# cosmology run with another random seed.
NYX_MOCK_VERSION = "Sept2025_include_Nyx_fid_rseed"

# separator of a simulation mock label and its reference (covariance) data
# set, e.g. "mpg_central@Karacayli2022"
MOCK_LAYOUT_SEPARATOR = "@"

# simulation archives loaded for mocks, reused by the mocks of one simulation
# on several reference data sets (loading the Nyx archive takes ~1 min)
_MOCK_ARCHIVES = {}


def _mock_archive(suite):
    """LaCE archive of the simulation mocks of ``suite`` ("mpg" or "nyx")."""
    if suite not in _MOCK_ARCHIVES:
        if suite == "mpg":
            _MOCK_ARCHIVES[suite] = set_archive(training_set="Cabayol23")
        else:
            from lace.archive.nyx_archive import NyxArchive

            _MOCK_ARCHIVES[suite] = NyxArchive(nyx_version=NYX_MOCK_VERSION)
    return _MOCK_ARCHIVES[suite]

# scale-cut options of the configuration applied by each observational reader
# (prefix of the data label); every other reader ignores them and keeps its
# own scale range. kmax_nyquist_fraction needs a pixel grid (DESI spectra).
SCALE_CUT_READERS = {
    "DESIY1": ("kmin_ikms", "kmax_ikms", "kmax_nyquist_fraction"),
    "Karacayli2024": ("kmax_ikms", "kmax_nyquist_fraction"),
    "Karacayli2022": ("kmin_ikms", "kmax_ikms"),
    "Walther2018": ("kmax_ikms",),
}


# per-reader scale cuts used when the top-level kmin_ikms, kmax_ikms and
# kmax_nyquist_fraction are null (YAML ``reader_scale_cuts``, where they are
# set; these are only the fallback for a configuration without that section)
READER_SCALE_CUTS = {
    "DESIY1": {"kmin_ikms": 1e-3, "kmax_ikms": None, "kmax_nyquist_fraction": 0.5, "max_cov": 1e3},
    "Karacayli2024": {"kmax_ikms": None, "kmax_nyquist_fraction": 0.5},
    "Karacayli2022": {"kmin_ikms": None, "kmax_ikms": 0.1},
    "Walther2018": {"kmax_ikms": 1.0},
}


def resolved_scale_cuts(args, data_label):
    """Scale cuts applied by the reader of ``data_label``.

    Parameters
    ----------
    args : cup1d.configuration.args.Args
        Configuration: a non-null top-level ``kmin_ikms``, ``kmax_ikms`` or
        ``kmax_nyquist_fraction`` replaces the reader's entry of
        ``reader_scale_cuts`` (which also holds reader-only cuts, e.g.
        ``max_cov`` of DESI DR1).

    Returns
    -------
    dict
        The cuts of the reader (empty for readers that keep their own range).
    """
    for prefix, options in SCALE_CUT_READERS.items():
        if data_label.startswith(prefix):
            table = getattr(args, "reader_scale_cuts", None) or READER_SCALE_CUTS
            cuts = dict(READER_SCALE_CUTS[prefix])
            cuts.update(table.get(prefix, {}))
            for option in options:
                value = getattr(args, option, None)
                if value is not None:
                    cuts[option] = value
            return cuts
    return {}


def scale_cut_options(data_label):
    """Return the scale-cut options applied by the reader of ``data_label``.

    Parameters
    ----------
    data_label : str
        Dataset label accepted by :func:`set_p1d`.

    Returns
    -------
    tuple of str
        Subset of ``("kmin_ikms", "kmax_ikms", "kmax_nyquist_fraction")``;
        empty for readers that keep their own scale range.
    """
    for prefix, options in SCALE_CUT_READERS.items():
        if data_label.startswith(prefix):
            return options
    return ()


def split_mock_label(data_label):
    """Split a simulation mock label into simulation and reference data set.

    Parameters
    ----------
    data_label : str
        ``"<sim>"`` (reference data set from ``synth_cov_label``) or
        ``"<sim>@<reference>"``, e.g. ``"mpg_central@Karacayli2022"``. The
        second form allows several mocks of one simulation, each on the
        grids and covariance of another data set (YAML ``data_label`` list).

    Returns
    -------
    tuple of (str, str or None)
        Simulation label and reference label (None without separator).
    """
    sim, sep, reference = data_label.partition(MOCK_LAYOUT_SEPARATOR)
    if sep and not reference:
        raise ValueError(f"data_label {data_label!r}: missing reference after {sep!r}")
    return sim, (reference if sep else None)


def is_synthetic_data_label(data_label):
    """Return whether a P1D label denotes generated rather than observed data.

    Parameters
    ----------
    data_label : str
        Dataset label accepted by :func:`set_p1d`.

    Returns
    -------
    bool
        True for simulation, forecast, ACCEL2, and Sherwood labels that
        require a theory prediction.
    """

    sim = split_mock_label(data_label)[0]
    return sim.startswith(("mpg", "nyx", "forecast")) or sim in {"accel2", "sherwood"}


def set_p1d(args, data_label, archive=None, theory=None):
    """Construct the P1D data object selected by a configuration label.

    Parameters
    ----------
    args : object
        Parsed Cup1D configuration.  Its covariance, smoothing, noise,
        redshift, and input-file options are used by the selected reader.
    data_label : str
        Label of the simulation, forecast, or observational data
        product to load. A simulation mock is ``"<sim>"`` (on the
        ``synth_cov_label`` data set) or ``"<sim>@<reference>"``, e.g.
        ``"mpg_central@Karacayli2022"`` (:func:`split_mock_label`); a forecast
        is ``"forecast_<reference>"``. Mocks and forecasts copy the grids,
        bin edges and covariance of the reference data set as read by
        :func:`set_p1d` itself (scale cuts of its reader) when it is a reader
        of :data:`SCALE_CUT_READERS`.
    archive : object, optional
        Already loaded simulation archive.  A compatible archive is reused;
        otherwise MPG mocks read the Cabayol23 archive and Nyx, ACCEL2 and
        Sherwood mocks the Nyx archive :data:`NYX_MOCK_VERSION`.
    theory : object, optional
        Theory object required for synthetic labels and used to generate mock
        P1D predictions.

    Returns
    -------
    BaseDataP1D
        Selected measurement or mock data object, with its ``data_label``
        attribute set to ``data_label``.

    Raises
    ------
    ValueError
        If a synthetic label lacks ``theory``, no compatible simulation exists,
        or the label is not implemented.
    """

    # top-level cuts, else the reader's entry of reader_scale_cuts
    cuts = resolved_scale_cuts(args, data_label)
    # settings of the smooth P1D scaling the emulator covariance
    smooth_settings = getattr(args, "smooth_p1d", None)

    sim_label, mock_reference = split_mock_label(data_label)
    if sim_label.startswith(("mpg", "nyx")) or sim_label in ("accel2", "sherwood"):
        if theory is None:
            raise ValueError("Must provide theory to set P1D from simulation")

        # set P1D from simulation

        ## check if we need to load another archive
        if archive is not None and sim_label in archive.list_sim:
            archive_mock = archive
        else:
            # MPG: Cabayol23 post-processing; Nyx, ACCEL2 and Sherwood: the
            # LaCE Nyx archive NYX_MOCK_VERSION
            archive_mock = _mock_archive("mpg" if sim_label.startswith("mpg") else "nyx")

        if sim_label not in archive_mock.list_sim:
            raise ValueError(
                sim_label + " not available in archive ",
                archive_mock.list_sim,
            )

        # get P1Ds from archive
        p1d_ideal = archive_mock.get_testing_data(sim_label)
        if len(p1d_ideal) == 0:
            raise ValueError("Could not set P1D data for", sim_label)
        archive_mock = None

        ## set P1Ds in kms
        if sim_label.startswith("mpg"):
            set_p1d_from_mock = data_gadget.Gadget_P1D
        elif sim_label.startswith("nyx") | (sim_label == "sherwood"):
            set_p1d_from_mock = data_nyx.Nyx_P1D
        else:
            set_p1d_from_mock = data_accel2.Accel2_P1D

        # reference data set: grids, bin edges and covariance, with the scale
        # cuts of its reader (as in an analysis of the measurement itself)
        cov_label = mock_reference or args.synth_cov_label
        cov_data = None
        if scale_cut_options(cov_label):
            cov_data = set_p1d(args, cov_label)

        data = set_p1d_from_mock(
            theory,
            p1d_ideal,
            input_sim=sim_label,
            data_cov_label=cov_label,
            apply_smoothing=args.apply_smoothing,
            add_noise=args.add_noise,
            seed=args.seed_noise,
            z_min=args.z_min,
            z_max=args.z_max,
            path_data=args.path_data,
            p1d_fname=args.p1d_fname,
            cov_data=cov_data,
        )
    elif data_label.startswith("forecast"):
        prefix, rest = data_label.split("_", 1)
        # reference data set with the scale cuts of its reader; the forecast
        # is the theory averaged over its bins, as in the likelihood
        reference = set_p1d(args, rest) if scale_cut_options(rest) else None
        data = forecast.Forecast_P1D(
            theory,
            data_label=rest,
            add_noise=args.add_noise,
            seed=args.seed_noise,
            z_min=args.z_min,
            z_max=args.z_max,
            reference=reference,
            k_rebin_factor=args.k_rebin_factor,
            n_k_emu=getattr(args, "n_k_emu", None),
            k_rebin_margin=getattr(args, "k_rebin_margin", 0.05),
        )
    elif data_label == "Chabanier2019":
        data = data_Chabanier2019.P1D_Chabanier2019(z_min=args.z_min, z_max=args.z_max)
    elif data_label == "Ravoux2023":
        data = data_Ravoux2023.P1D_Ravoux2023(z_min=args.z_min, z_max=args.z_max)
    elif data_label == "Karacayli2024":
        data = data_Karacayli2024.P1D_Karacayli2024(
            z_min=args.z_min,
            z_max=args.z_max,
            kmax_nyq=cuts["kmax_nyquist_fraction"],
            kmax_kms=cuts["kmax_ikms"],
            smooth_settings=smooth_settings,
        )
    elif data_label == "Karacayli2022":
        # The HIRES reader applies its scale selection before constructing the
        # per-redshift and full covariance arrays, keeping them consistent.
        data = data_Karacayli2022.P1D_Karacayli2022(
            kmax_kms=cuts["kmax_ikms"],
            kmin_kms=cuts["kmin_ikms"],
            smooth_settings=smooth_settings,
            z_min=args.z_min,
            z_max=args.z_max,
        )
    elif data_label == "Walther2018":
        data = data_Walther2018.P1D_Walther2018(
            z_min=args.z_min,
            z_max=args.z_max,
            kmax_kms=cuts["kmax_ikms"],
            smooth_settings=smooth_settings,
        )
    elif data_label.startswith("DESIY1"):
        data = data_DESIY1.P1D_DESIY1(
            data_label=data_label,
            z_min=args.z_min,
            z_max=args.z_max,
            cov_syst_type=args.cov_syst_type,
            p1d_fname=args.p1d_fname,
            cov_fname=getattr(args, "p1d_cov_fname", None),
            data_bias=args.data_bias,
            kmin_ikms=cuts["kmin_ikms"],
            kmax_ikms=cuts["kmax_ikms"],
            kmax_nyquist_fraction=cuts["kmax_nyquist_fraction"],
            max_cov=cuts["max_cov"],
            smooth_settings=smooth_settings,
        )
    else:
        raise ValueError(f"data_label {data_label} not implemented")

    data.data_label = data_label

    # a mock or forecast applies the cuts of its reference data set
    applied = scale_cut_options(data_label)
    if is_synthetic_data_label(data_label):
        sim_label, mock_reference = split_mock_label(data_label)
        if sim_label.startswith("forecast"):
            mock_reference = sim_label.split("_", 1)[1]
        applied = scale_cut_options(mock_reference or args.synth_cov_label)
    for option in ("kmin_ikms", "kmax_ikms", "kmax_nyquist_fraction"):
        value = getattr(args, option, None)
        if value is not None and option not in applied:
            warn_once(
                f"{option} = {value} is not applied to {data_label}: this "
                "data set keeps its own scale range",
                key=(option, data_label),
            )

    return data
