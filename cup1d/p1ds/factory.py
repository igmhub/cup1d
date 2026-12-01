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

    return (
        data_label.startswith(("mpg", "nyx", "forecast"))
        or data_label in {"accel2", "sherwood"}
    )


def set_p1d(args, data_label, archive=None, theory=None):
    """Construct the P1D data object selected by a configuration label.

    Parameters
    ----------
    args : object
        Parsed Cup1D configuration.  Its covariance, smoothing, noise,
        redshift, and input-file options are used by the selected reader.
    data_label : str
        Label of the simulation, forecast, or observational data
        product to load.
    archive : object, optional
        Already loaded simulation archive.  A compatible archive is reused;
        otherwise the configured training archive is loaded.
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

    if (
        data_label.startswith("mpg")
        | data_label.startswith("nyx")
        | (data_label == "accel2")
        | (data_label == "sherwood")
    ):
        if theory is None:
            raise ValueError("Must provide theory to set P1D from simulation")

        # set P1D from simulation

        ## check if we need to load another archive
        load_archive = False
        if archive is not None:
            if data_label in archive.list_sim:
                archive_mock = archive
            else:
                load_archive = True
        else:
            load_archive = True

        if load_archive:
            if data_label.startswith("mpg"):
                archive_mock = set_archive(training_set=args.training_set)
            elif data_label.startswith("nyx"):
                archive_mock = set_archive(training_set=args.training_set)
            elif data_label == "sherwood":
                archive_mock = set_archive(training_set=args.training_set)
            elif data_label == "accel2":
                archive_mock = None
            else:
                raise ValueError("data_label", data_label, "not implemented")

        if data_label != "accel2":
            if data_label not in archive_mock.list_sim:
                raise ValueError(
                    data_label + " not available in archive ",
                    archive_mock.list_sim,
                )
        ##

        # get P1Ds from archive
        if data_label != "accel2":
            p1d_ideal = archive_mock.get_testing_data(data_label)
            if len(p1d_ideal) == 0:
                raise ValueError("Could not set P1D data for", data_label)
            else:
                archive_mock = None
        else:
            p1d_ideal = None

        ## set P1Ds in kms
        if data_label.startswith("mpg"):
            set_p1d_from_mock = data_gadget.Gadget_P1D
        elif data_label.startswith("nyx") | (data_label == "sherwood"):
            set_p1d_from_mock = data_nyx.Nyx_P1D
        elif data_label == "accel2":
            set_p1d_from_mock = data_accel2.Accel2_P1D
        else:
            raise ValueError("data_label", data_label, "not implemented")

        data = set_p1d_from_mock(
            theory,
            p1d_ideal,
            input_sim=data_label,
            data_cov_label=args.synth_cov_label,
            apply_smoothing=args.apply_smoothing,
            add_noise=args.add_noise,
            seed=args.seed_noise,
            z_min=args.z_min,
            z_max=args.z_max,
            path_data=args.path_data,
            p1d_fname=args.p1d_fname,
        )
    elif data_label.startswith("forecast"):
        prefix, rest = data_label.split("_", 1)
        data = forecast.Forecast_P1D(
            theory,
            data_label=rest,
            add_noise=args.add_noise,
            seed=args.seed_noise,
            z_min=args.z_min,
            z_max=args.z_max,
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

    applied = scale_cut_options(data_label)
    for option in ("kmin_ikms", "kmax_ikms", "kmax_nyquist_fraction"):
        value = getattr(args, option, None)
        if value is not None and option not in applied:
            warn_once(
                f"{option} = {value} is not applied to {data_label}: this "
                "data set keeps its own scale range",
                key=(option, data_label),
            )

    return data
