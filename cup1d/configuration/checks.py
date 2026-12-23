"""Warnings for configuration options that have no effect.

An option set to a non-default value that the selected data, emulator or
model ignores is almost always a mistake (e.g. ``vary_alphas`` with an MPG
emulator). :func:`warn_ineffective_options` reports each such option once
per process, on MPI rank 0 only (:func:`cup1d.utils.warn_once.warn_once`).
The scale cuts ``kmin_ikms``/``kmax_ikms``/``kmax_nyquist_fraction`` are
checked per data set by :func:`cup1d.p1ds.factory.set_p1d`.
"""

from cup1d.utils.warn_once import warn_once


def _differs(value, default):
    """Return whether a configured value differs from its default."""
    try:
        import numpy as np

        if isinstance(value, dict) and isinstance(default, dict):
            return value.keys() != default.keys() or any(
                _differs(value[key], default[key]) for key in value
            )
        return not bool(np.all(np.asarray(value, dtype=object) == np.asarray(default, dtype=object)))
    except (TypeError, ValueError):
        return value != default


def ineffective_options(args):
    """List the options set to a non-default value that have no effect.

    Parameters
    ----------
    args : cup1d.configuration.args.Args
        Resolved configuration.

    Returns
    -------
    list of (str, str)
        Option name and the reason it is ignored.
    """
    from cup1d.configuration import make_cm2026_defaults
    from cup1d.emulator.factory import is_forestflow_label
    from cup1d.p1ds.factory import is_synthetic_data_label

    defaults = make_cm2026_defaults(getattr(args, "run_kind", "mock" if getattr(args, "synthetic", False) else "data"))

    def changed(name, section=None):
        if section is None:
            return name in defaults and _differs(getattr(args, name, None), defaults[name])
        values, base = getattr(args, section, {}), defaults.get(section, {})
        return name in base and name in values and _differs(values[name], base[name])

    labels = [args.data_label] if isinstance(args.data_label, str) else list(args.data_label)
    desi = any(label.startswith("DESIY1") for label in labels)
    synthetic = any(is_synthetic_data_label(label) for label in labels)
    forestflow = is_forestflow_label(args.emulator_label)
    out = []
    if changed("path_data") and not synthetic:
        out.append(("path_data", "read only by the simulation-mock readers"))
    if changed("p1d_fname") and not (desi or synthetic):
        out.append(("p1d_fname", "read only by the DESI DR1 and simulation-mock readers"))
    for name in ("p1d_cov_fname", "cov_syst_type", "data_bias"):
        if changed(name) and not desi:
            out.append((name, "read only by the DESI DR1 reader"))
    if changed("vary_alphas") and args.vary_alphas and not (
            "nyx" in args.emulator_label or "Nyx" in args.emulator_label):
        out.append(("vary_alphas", f"nrun is varied only with Nyx emulators, not {args.emulator_label}"))
    if changed("projection") and not forestflow:
        out.append(("projection", f"{args.emulator_label} predicts the P1D directly (no projection)"))
    if args.fid_cont.get("metal_model_type") != "Kaiser":
        for name in ("kaiser_dv_max_kms", "kaiser_damping"):
            if changed(name, "fid_cont"):
                out.append((f"fid_cont.{name}", "used only with metal_model_type: Kaiser"))
    if not getattr(args, "use_hull", True):
        for name in ("hull_margin", "hull_reject", "hull_extend"):
            if changed(name):
                out.append((name, "without a hull it only widens the As, ns priors not set in cosmo_priors"
                            if name == "hull_extend" else "used only with use_hull: true"))
    if changed("cosmo_prior_expansion") and getattr(args, "cosmo_prior_nsigma", None) is not None:
        out.append(("cosmo_prior_expansion", "As/ns bounds come from cosmo_prior_nsigma"))
    if changed("nrun_prior_half_width") and not (
            args.vary_alphas and ("nyx" in args.emulator_label or "Nyx" in args.emulator_label)):
        out.append(("nrun_prior_half_width", "nrun is not varied"))
    direct = args.emulator_label == "arinyo_direct"
    if not direct and any(changed(name, "fid_arinyo") for name in defaults.get("fid_arinyo", {})):
        out.append(("fid_arinyo", "used only with emulator_label: arinyo_direct"))
    if direct:
        for name in [f"n_{family}" for family in args.igm_params] + ["priors", "tau_prior_rescalings"]:
            if changed(name, "fid_igm"):
                out.append((f"fid_igm.{name}", "arinyo_direct fits the Arinyo coefficients, not the IGM "
                            "(the fiducial IGM gives only the mean flux of the metal model)"))
        for name in ("hull_margin", "hull_reject", "hull_extend"):
            if changed(name) and getattr(args, "use_hull", True):
                out.append((name, "arinyo_direct has no training hull (set use_hull: false)"))
    if changed("tau_training_rescalings", "fid_igm") and not args.fid_igm.get("tau_prior_rescalings", False):
        out.append(("fid_igm.tau_training_rescalings", "used only with tau_prior_rescalings: true"))
    # cosmological prior bounds act only on free parameters
    from cup1d.likelihood.parameters import set_free_likelihood_parameters

    free = set(set_free_likelihood_parameters(args, emulator_label=args.emulator_label))
    base_priors = defaults.get("cosmo_priors", {})
    for name, bounds in (getattr(args, "cosmo_priors", None) or {}).items():
        if name in free or not _differs(bounds, base_priors.get(name)):
            continue
        out.append((f"cosmo_priors.{name}",
                    f"{name} is not a free parameter (free cosmology: "
                    f"{', '.join(sorted(free & {'As', 'ns', 'nrun'})) or 'none'}); natively only "
                    "As, ns (and nrun with a Nyx emulator and vary_alphas) can be free. The "
                    "bounds are applied (flat prior, Cobaya prior and domain) whenever it is free"))
    # pivot redshifts act only on pivot-type histories
    for section, key in (("fid_igm", "z_0"), ("fid_cont", "metal_z_0"), ("fid_cont", "hcd_z_0"),
                         ("fid_syst", "z_0")):
        if not changed(key, section):
            continue
        values = getattr(args, section, {})
        families = [name[2:] for name in values if name.startswith("n_")]
        if section == "fid_igm":
            families = list(args.igm_params)
        elif key == "metal_z_0":
            families = [name for name in families if not name.startswith("HCD")]
        elif key == "hcd_z_0":
            families = [name for name in families if name.startswith("HCD")]
        pivot = [name for name in families if values.get(f"{name}_ztype") == "pivot"]
        if not pivot and not (key == "hcd_z_0" and values.get("hcd_model_type") == "new_rogers"):
            out.append((f"{section}.{key}", "no history of this section has ztype: pivot"))
    return out


def warn_ineffective_options(args):
    """Warn once (rank 0) about every option of :func:`ineffective_options`.

    Parameters
    ----------
    args : cup1d.configuration.args.Args
        Resolved configuration.
    """
    for name, reason in ineffective_options(args):
        warn_once(f"configuration option {name} is set but has no effect: {reason}",
                  key=("ineffective-option", name))
