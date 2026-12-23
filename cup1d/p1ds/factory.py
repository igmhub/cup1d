import copy

import numpy as np

from cup1d.utils.warn_once import warn_once
from cup1d.p1ds.synthetic import (
    data_gadget,
    data_nyx,
    data_accel2,
    data_priya,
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
from lace.configuration import NYX_VERSION

# Nyx archive release read for Nyx, ACCEL2 and Sherwood simulation mocks (the
# training set of lace_nyx); its nyx_seed is the fiducial (nyx_central)
# cosmology run with another random seed.
NYX_MOCK_VERSION = NYX_VERSION  # lace/configuration/versions.py

# separator of a simulation mock label and its reference (covariance) data
# set, e.g. "mpg_central@Karacayli2022"
MOCK_LAYOUT_SEPARATOR = "@"

# simulation archives loaded for mocks, reused by the mocks of one simulation
# on several reference data sets (loading the Nyx archive takes ~1 min)
_MOCK_ARCHIVES = {}

# snapshot quantities interpolated linearly in z by replace_snapshots (P1D and
# mean flux are interpolated in log)
_SNAPSHOT_LINEAR = ("T0", "gamma", "sigT_Mpc", "kF_Mpc")


def override_snapshots(records, fname, fprint=print):
    """Replace the simulation P1D of each snapshot by one read from a file (validation mocks).

    Parameters
    ----------
    records : list of dict
        Archive snapshots (``z``, ``k_iMpc``, ``P1D_Mpc``), modified in place.
    fname : str
        ``.npz`` with ``z`` (n_z,), ``k_iMpc`` (n_k,) and ``P1D_Mpc`` (n_z, n_k): the P1D replacing
        that of the snapshot at the same z (within 1e-3), log-interpolated in k onto its grid
        (constant ratio to the original outside the file's k range). Snapshots absent from the
        file raise. Everything else (IGM, cosmology, smoothing, observation model) is unchanged.

    Returns
    -------
    list of dict
        The same records.
    """
    d = np.load(fname)
    zs, k, p = np.asarray(d["z"], float), np.asarray(d["k_iMpc"], float), np.asarray(d["P1D_Mpc"], float)
    for rec in records:
        j = np.flatnonzero(np.abs(zs - rec["z"]) < 1e-3)
        if j.size == 0:
            raise ValueError(f"mock_p1d_file {fname}: no P1D at z = {rec['z']}")
        kr = np.asarray(rec["k_iMpc"], float)
        orig = np.asarray(rec["P1D_Mpc"], float)
        ok = kr > 0
        # log ratio new / original on the file grid, held constant beyond its ends
        lr = np.log(p[j[0]]) - np.log(np.interp(k, kr[ok], orig[ok]))
        new = orig.copy()
        new[ok] = orig[ok] * np.exp(np.interp(np.log(kr[ok]), np.log(k), lr))
        rec["P1D_Mpc"] = new
    fprint(f"mock_p1d_file: P1D of {len(records)} snapshots replaced from {fname}")
    return records


def replace_snapshots(records, zs, fprint=print):
    """Replace broken simulation snapshots by interpolation of their neighbours.

    Each snapshot at a redshift in ``zs`` is rebuilt from the nearest valid
    snapshots below and above it (snapshots in ``zs`` are never used as
    neighbours): ``P1D_Mpc`` (at fixed ``k_iMpc``) and ``mF`` interpolated
    linearly in z in log, and ``T0``, ``gamma``, ``sigT_Mpc`` and ``kF_Mpc``
    linearly in z (NaN if a neighbour lacks it). The other fields (``z``,
    ``dkms_diMpc``, linear-power parameters) are those of the replaced
    snapshot, set by the cosmology rather than the simulation output.

    Parameters
    ----------
    records : list of dict
        ``get_testing_data`` output, one entry per snapshot (modified in place).
    zs : sequence of float
        Redshifts of the snapshots to replace.

    Returns
    -------
    list of dict
        ``records`` with the replaced snapshots.
    """
    zsnap = np.array([r["z"] for r in records], dtype=float)
    bad = np.zeros(len(records), dtype=bool)
    for z in zs:
        match = np.isclose(zsnap, z, atol=1e-3)
        if not match.any():
            raise ValueError(f"mock_replace_z: no snapshot at z = {z} (snapshots {zsnap})")
        bad |= match
    for i in np.flatnonzero(bad):
        below = [j for j in range(len(records)) if not bad[j] and zsnap[j] < zsnap[i]]
        above = [j for j in range(len(records)) if not bad[j] and zsnap[j] > zsnap[i]]
        if not below or not above:
            raise ValueError(f"mock_replace_z: z = {zsnap[i]} has no valid neighbour on both sides")
        lo = max(below, key=lambda j: zsnap[j])
        hi = min(above, key=lambda j: zsnap[j])
        w = (zsnap[i] - zsnap[lo]) / (zsnap[hi] - zsnap[lo])
        rlo, rhi, rec = records[lo], records[hi], records[i]
        if not np.allclose(rlo["k_iMpc"], rhi["k_iMpc"]) or not np.allclose(rlo["k_iMpc"], rec["k_iMpc"]):
            raise ValueError("mock_replace_z: snapshots on different k grids")
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = (1 - w) * np.log(rlo["P1D_Mpc"]) + w * np.log(rhi["P1D_Mpc"])
        rec["P1D_Mpc"] = np.where(np.isfinite(logp), np.exp(logp),
                                  (1 - w) * rlo["P1D_Mpc"] + w * rhi["P1D_Mpc"])
        rec["mF"] = float(np.exp((1 - w) * np.log(rlo["mF"]) + w * np.log(rhi["mF"])))
        for key in _SNAPSHOT_LINEAR:
            if key in rec:
                vlo, vhi = rlo.get(key), rhi.get(key)
                ok = vlo is not None and vhi is not None and np.isfinite(vlo) and np.isfinite(vhi)
                rec[key] = float((1 - w) * vlo + w * vhi) if ok else np.nan
        for key in ("P3D_Mpc", "P1D_Mpc_smooth"):
            rec.pop(key, None)
        fprint(f"mock_replace_z: snapshot z = {zsnap[i]:g} interpolated from z = {zsnap[lo]:g} "
               f"and {zsnap[hi]:g}")
    return records


def average_snapshots(simulations, fprint=print):
    """Average the snapshots of several simulations of one cosmology.

    Only redshifts present in every simulation are kept. ``P1D_Mpc`` and
    ``mF`` are averaged in log, ``T0``, ``gamma``, ``sigT_Mpc`` and ``kF_Mpc``
    linearly (ignoring NaN); the other fields are those of the first
    simulation (``z``, ``dkms_diMpc`` and the linear power are set by the
    shared cosmology).

    Parameters
    ----------
    simulations : list of list of dict
        ``get_testing_data`` outputs, the first one setting the other fields.

    Returns
    -------
    list of dict
        Averaged snapshots of the first simulation.
    """
    first = simulations[0]
    out = []
    for rec in first:
        group = [rec]
        for other in simulations[1:]:
            match = [r for r in other if abs(r["z"] - rec["z"]) < 1e-3]
            if not match:
                break
            group.append(match[0])
        if len(group) < len(simulations):
            fprint(f"mock_average_sims: z = {rec['z']:g} dropped (not in every simulation)")
            continue
        for r in group[1:]:
            if not np.allclose(r["k_iMpc"], rec["k_iMpc"]):
                raise ValueError("mock_average_sims: snapshots on different k grids")
            cp_a, cp_b = rec.get("cosmo_params", {}), r.get("cosmo_params", {})
            fields = ("H0", "ombh2", "omch2", "As", "ns", "nrun", "mnu", "omk", "w")
            for field in fields:
                if field in cp_a and field in cp_b and not np.isclose(cp_a[field], cp_b[field], rtol=1e-5, atol=0):
                    raise ValueError(f"mock_average_sims: inconsistent cosmology ({field})")
        new = dict(rec)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.mean([np.log(r["P1D_Mpc"]) for r in group], axis=0)
        new["P1D_Mpc"] = np.where(np.isfinite(logp), np.exp(logp),
                                  np.mean([r["P1D_Mpc"] for r in group], axis=0))
        new["mF"] = float(np.exp(np.mean([np.log(r["mF"]) for r in group])))
        for key in _SNAPSHOT_LINEAR:
            if key in rec:
                values = np.array([np.nan if r.get(key) is None else r[key] for r in group], dtype=float)
                new[key] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
        for key in ("P3D_Mpc", "P1D_Mpc_smooth"):
            new.pop(key, None)
        out.append(new)
    return out


def _mock_archive(suite):
    """LaCE archive of the simulation mocks of ``suite`` ("mpg" or "nyx")."""
    if suite not in _MOCK_ARCHIVES:
        if suite == "mpg":
            _MOCK_ARCHIVES[suite] = set_archive(training_set="Cabayol23_fixp3d")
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
        True for simulation, forecast, PRIYA, ACCEL2, and Sherwood labels that
        require a theory prediction.
    """

    sim = split_mock_label(data_label)[0]
    return sim.startswith(("mpg", "nyx", "priya", "forecast")) or sim in {"accel2", "sherwood"}


class _NoResolution:
    """Stand-in systematics model of the true theory for data without the DESI resolution correction."""

    def get_contamination(self, z, k_ikms, like_params=None):
        return [np.ones_like(np.asarray(k, dtype=float)) for k in k_ikms]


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
        otherwise MPG mocks read the Cabayol23_fixp3d archive and Nyx, ACCEL2 and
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
    # synthetic data: covariance scaled to their signal, P1D scaling the emulator error
    synthetic_options = dict(
        cov_scaling=getattr(args, "mock_cov_scaling", None) or "signal",
        emu_cov_p1d=getattr(args, "emu_cov_p1d", None) or "lya",
        smooth_settings=smooth_settings,
    )

    if theory is not None:
        from cup1d.models.observation import applies_resolution

        if not applies_resolution(data_label, getattr(args, "syst_data_labels", None),
                                  getattr(args, "synth_cov_label", None)):
            # synthetic high-resolution data: no DESI resolution correction in the truth either
            theory = copy.copy(theory)
            theory.model_syst = _NoResolution()

    sim_label, mock_reference = split_mock_label(data_label)
    if sim_label.startswith(("mpg", "nyx", "priya")) or sim_label in ("accel2", "sherwood"):
        if theory is None:
            raise ValueError("Must provide theory to set P1D from simulation")

        # set P1D from simulation

        ## check if we need to load another archive
        is_priya = sim_label.startswith("priya")
        if is_priya:
            # P1D files in data/priya, no LaCE archive
            archive_mock = None
        elif archive is not None and sim_label in archive.list_sim:
            archive_mock = archive
        else:
            # MPG: Cabayol23_fixp3d post-processing; Nyx, ACCEL2 and Sherwood: the
            # LaCE Nyx archive NYX_MOCK_VERSION
            archive_mock = _mock_archive("mpg" if sim_label.startswith("mpg") else "nyx")

        if not is_priya and sim_label not in archive_mock.list_sim:
            raise ValueError(
                sim_label + " not available in archive ",
                archive_mock.list_sim,
            )

        # get P1Ds from archive (copies: smoothing modifies them in place and
        # the archive is cached across data sets)
        if is_priya:
            p1d_ideal = data_priya.load_data(sim_label)
        else:
            p1d_ideal = copy.deepcopy(archive_mock.get_testing_data(sim_label))
        if len(p1d_ideal) == 0:
            raise ValueError("Could not set P1D data for", sim_label)
        replace_z = getattr(args, "mock_replace_z", None)
        if replace_z:
            p1d_ideal = replace_snapshots(p1d_ideal, replace_z)
        p1d_file = getattr(args, "mock_p1d_file", None)
        if p1d_file:
            p1d_ideal = override_snapshots(p1d_ideal, p1d_file)
        average = getattr(args, "mock_average_sims", None)
        if average and is_priya:
            raise ValueError("mock_average_sims: the PRIYA simulations have different cosmologies")
        if average:
            others = []
            for other_label, other_replace in average.items():
                records = copy.deepcopy(archive_mock.get_testing_data(other_label))
                if other_replace:
                    records = replace_snapshots(records, other_replace)
                others.append(records)
            p1d_ideal = average_snapshots([p1d_ideal] + others)
        archive_mock = None

        ## set P1Ds in kms
        if sim_label.startswith("mpg"):
            set_p1d_from_mock = data_gadget.Gadget_P1D
        elif sim_label.startswith("nyx") | (sim_label == "sherwood"):
            set_p1d_from_mock = data_nyx.Nyx_P1D
        elif is_priya:
            set_p1d_from_mock = data_priya.Priya_P1D
        else:
            set_p1d_from_mock = data_accel2.Accel2_P1D

        # reference data set: grids, bin edges and covariance, with the scale
        # cuts of its reader (as in an analysis of the measurement itself)
        cov_label = mock_reference or args.synth_cov_label
        cov_data = None
        if scale_cut_options(cov_label):
            cov_data = set_p1d(args, cov_label)

        mock_options = {"synthetic_options": synthetic_options}
        from cup1d.p1ds.synthetic.single_fluid_ic import has_single_fluid_ic
        ic_form = getattr(args, "mock_ic_correction", None)  # off by default (2026-12-10)
        if ic_form and has_single_fluid_ic(sim_label):
            mock_options["single_fluid_ic"] = ic_form
            print(f"mock {sim_label}: corrected from single- to two-fluid initial conditions ({ic_form})")
        if issubclass(set_p1d_from_mock, data_accel2.Accel2_P1D):
            # ACCEL2 snapshots are 0.4-1.0 apart in z: smooth them, then
            # interpolate the P1D to the data redshifts, each with its own
            # data covariance (PRIYA: snapshots at the data redshifts, same loader)
            mock_options["interp_to_cov"] = True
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
            **mock_options,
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
            synthetic_options=synthetic_options,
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
