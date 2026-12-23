"""Defaults and generic derivation rules for the CM2026 analysis."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cup1d.configuration.loader import restore_runtime_types
from cup1d.utils.utils import get_output_root, get_path_repo

_CONFIG_DIR = Path(get_path_repo("cup1d")) / "configs" / "cm2026"
_DEFAULTS_FILE = _CONFIG_DIR / "cm2026_defaults.yaml"
# Layers on top of the general defaults, holding only the options of one kind of run
# (decision 2026-12-18): synthetic (forecasts and mocks: truths, noise, covariance of the
# synthetic data) and mock (simulation mocks only). Real data needs no layer so far.
_LAYER_FILES = {
    "synthetic": _CONFIG_DIR / "cm2026_synthetic_layer.yaml",
    "mock": _CONFIG_DIR / "cm2026_mock_layer.yaml",
}
# layers applied, in order, for each kind of run
RUN_KINDS = {"data": (), "forecast": ("synthetic",), "mock": ("synthetic", "mock")}
_CONFIG_GROUPS = (
    (
        "Data",
        (
            "data_label",
            "data_bias",
            "exclude_redshifts", "z_min",
            "z_max",
            "zbin_width",
            "k_rebin_factor",
            "k_rebin_margin",
            "n_k_emu",
            "shared_k_grid",
            "kmin_ikms",
            "kmax_ikms",
            "kmax_nyquist_fraction",
            "reader_scale_cuts",
            "p1d_fname",
            "p1d_cov_fname",
            "path_data",
        ),
    ),
    (
        "Synthetic data",
        (
            "true_cosmo_label",
            "true_igm",
            "true_cont",
            "true_syst",
            "apply_smoothing",
            "mock_replace_z",
            "mock_p1d_file",
            "mock_average_sims",
            "mock_ic_correction",
            "synth_cov_label",
            "add_noise",
            "seed_noise",
            "emu_cov_p1d",
            "mock_cov_scaling",
        ),
    ),
    ("Emulator", ("emulator_label", "projection", "emu_resolution_correction")),
    (
        "Cosmology",
        ("fid_cosmo_label", "z_star", "kp_kms", "fix_cosmo", "vary_alphas", "cobaya_H0_domain",
         "cobaya_snapshot_nodes", "cobaya_camb_extra_args"),
    ),
    ("IGM model", ("igm_params", "fid_igm", "fid_arinyo")),
    ("Contamination model", ("fid_cont",)),
    ("Instrumental systematics", ("fid_syst", "syst_data_labels", "ic_correction")),
    ("Covariance", ("smooth_p1d", "include_logdet", "analytic_marg", "cov_syst_type", "emu_cov_type", "emu_cov_bin_average", "emu_cov_label", "emu_cov_terms", "covariance_method", "extra_cov_file", "cov_factor", "cov_factor_by_dataset")),
    ("Priors", ("use_star_priors", "prior_Gauss_rms", "cont_log_amp_min", "Gauss_priors", "cosmo_prior_nsigma", "cosmo_prior_expansion", "nrun_prior_half_width", "cosmo_priors", "use_hull", "hull_margin", "hull_reject", "hull_extend")),
    (
        "Inference",
        (
            "fit_type",
            "min_log_like",
            "minimizer",
            "errors",
            "mcmc",
            "numerical_backend",
            "sampler",
            "nuts",
            "initial_sampling_values",
            "file_ic",
            "path_ic",
        ),
    ),
    (
        "Output and runtime",
        (
            "out_folder",
            "path_out",
            "verbose",
            "name_variation",
        ),
    ),
)


def make_cm2026_defaults(kind: str = "data") -> dict[str, Any]:
    """Load the CM2026 defaults of one kind of run: the general defaults plus its layers.

    Parameters
    ----------
    kind : {"data", "forecast", "mock"}, default="data"
        Kind of run (:data:`RUN_KINDS`): real data use the general defaults alone,
        forecasts add the synthetic layer, simulation mocks the synthetic and mock layers.

    Returns
    -------
    dict
        Resolved configuration with runtime NumPy arrays, local
        initial-condition path, and top-level options in canonical order.

    Raises
    ------
    ValueError
        If ``kind`` is unknown or a layer repeats an option already declared.
    """

    if kind not in RUN_KINDS:
        raise ValueError(f"kind must be one of {sorted(RUN_KINDS)}, got {kind!r}")
    config = _load_yaml_mapping(_DEFAULTS_FILE)
    for layer in RUN_KINDS[kind]:
        options = _load_yaml_mapping(_LAYER_FILES[layer])
        repeated = sorted(options.keys() & config.keys())
        if repeated:
            raise ValueError(f"{_LAYER_FILES[layer].name} repeats options declared before it: {repeated}")
        config.update(options)
    return _finish_defaults(config)


def make_cm2026_synth_defaults() -> dict[str, Any]:
    """Load the defaults of simulation mocks (general, synthetic and mock layers).

    Kept for compatibility: ``make_cm2026_defaults("mock")``.
    """

    return make_cm2026_defaults("mock")


def layer_options() -> dict[str, list[str]]:
    """Top-level options declared by each defaults file: ``general`` and every layer.

    Returns
    -------
    dict
        ``{"general": [...], "synthetic": [...], "mock": [...]}``.
    """

    out = {"general": list(_load_yaml_mapping(_DEFAULTS_FILE))}
    for layer, filename in _LAYER_FILES.items():
        out[layer] = list(_load_yaml_mapping(filename))
    return out


def _load_yaml_mapping(filename: Path) -> dict[str, Any]:
    """Read one defaults YAML file, which must be a mapping."""

    with filename.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"CM2026 defaults in {filename} must be a mapping")
    return config


def _read_defaults(filename: Path) -> dict[str, Any]:
    """Load and normalize one packaged CM2026 defaults file.

    Parameters
    ----------
    filename : pathlib.Path
        Packaged YAML defaults file.

    Returns
    -------
    dict
        Deep-copied configuration with restored array types, local
        initial-condition path, and canonical top-level key order.

    Raises
    ------
    ValueError
        If the YAML root is not a mapping.
    """

    return _finish_defaults(_load_yaml_mapping(filename))


def _finish_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Local initial-condition path, runtime types and canonical order of merged defaults."""

    config = deepcopy(config)
    config["path_ic"] = str(Path(get_path_repo("cup1d")) / "data" / "ics")
    return _organize_config(restore_runtime_types(config))


def update_cm2026_derived(
    config: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Refresh nodes and covariance factors derived from CM2026 settings.

    Parameters
    ----------
    config : dict
        Resolved configuration mutated in place.
    overrides : dict
        User-supplied nested values. Explicit node grids and covariance
        redshifts are retained instead of being regenerated.

    Returns
    -------
    dict
        The same ``config`` object after derived updates.

    Notes
    -----
    IGM and contaminant node grids are geometric in redshift, systematics
    grids are linear, and covariance factors are expanded to one value per
    covariance redshift.
    """

    if config.get("out_folder") is None:
        # Fallback only: analysis YAML files should set out_folder explicitly
        # (scripts/data/data_sampler.py --path_out relies on this derivation).
        # ``<path_out>/<data_label>/<name_variation or fit_type>/<emulator_label>``,
        # e.g. ``DESIY1_QMLE3/global_opt/...`` or ``DESIY1_QMLE3/no_inflate/...``.
        # Several data sets are joined with ``__``, e.g.
        # ``DESIY1_QMLE3__Karacayli2022/global_opt/...``.
        data_label = config["data_label"]
        if isinstance(data_label, (list, tuple)):
            data_label = "__".join(data_label)
        variation = config.get("name_variation") or config["fit_type"]
        config["out_folder"] = str(
            Path(config["path_out"]) / data_label / variation / config["emulator_label"]
        )
    # a relative out_folder (or path_out) resolves against the output root, not
    # the current directory (cup1d.utils.utils.get_output_root)
    out_folder = Path(config["out_folder"]).expanduser()
    if not out_folder.is_absolute():
        out_folder = get_output_root() / out_folder
    config["out_folder"] = str(out_folder)

    z_min = config["z_min"]
    z_max = config["z_max"]

    parameter_sections = {
        "fid_igm": config["igm_params"],
        "fid_cont": _parameter_names(config["fid_cont"]),
        "fid_syst": _parameter_names(config["fid_syst"]),
        "fid_arinyo": _parameter_names(config["fid_arinyo"]),
    }
    for section, names in parameter_sections.items():
        values = config[section]
        for name in names:
            n_nodes = values.get(f"n_{name}", 0)
            nodes_key = f"{name}_znodes"
            if n_nodes > 0 and not _provided(overrides, section, nodes_key):
                if n_nodes == 1:
                    nodes = np.asarray([config["z_star"]])
                elif section == "fid_syst":
                    nodes = np.linspace(z_min, z_max, n_nodes)
                else:
                    nodes = np.geomspace(z_min, z_max, n_nodes)
                values[nodes_key] = nodes
            elif (
                n_nodes == 0
                and str(values.get(f"{name}_ztype", "")).startswith("interp")
                and not _provided(overrides, section, nodes_key)
            ):
                # fixed interp history (no free node): one node at z_star, so
                # the history stores one value, constant in z (CoefficientHistories)
                values[nodes_key] = np.asarray([config["z_star"]])

    if not _provided(overrides, "cov_factor", "z"):
        width = config["zbin_width"]
        config["cov_factor"]["z"] = np.arange(
            z_min, z_max + 0.5 * width, width
        )

    n_cov = len(config["cov_factor"]["z"])
    for name in ("val_stat", "val_syst", "val_emu", "val_full"):
        config["cov_factor"][name] = _expand_cov_factor(
            config["cov_factor"][name], n_cov, f"cov_factor.{name}"
        )

    return config


def _expand_cov_factor(value: Any, n_cov: int, name: str) -> np.ndarray:
    """Expand a covariance factor to one value per covariance redshift.

    Parameters
    ----------
    value : float or sequence of float
        A scalar (or one-element sequence) applied at every redshift, or one
        value per entry of ``cov_factor.z``.
    n_cov : int
        Number of covariance redshifts.
    name : str
        Dotted option name used in error messages.

    Returns
    -------
    ndarray
        Array of length ``n_cov``.

    Raises
    ------
    ValueError
        If a sequence has neither one nor ``n_cov`` elements.
    """

    values = np.atleast_1d(np.asarray(value, dtype=float))
    if values.size == 1:
        return np.full(n_cov, values[0])
    if values.size != n_cov:
        raise ValueError(
            f"{name} has {values.size} values but cov_factor.z has {n_cov} "
            "redshifts; give one value or one per redshift"
        )
    return values.copy()


def _provided(overrides: dict[str, Any], section: str, name: str) -> bool:
    """Return whether an override explicitly supplies a section key.

    Parameters
    ----------
    overrides : dict
        Nested user-provided configuration mapping.
    section, name : str
        Section and direct child key to inspect.

    Returns
    -------
    bool
        True only when ``overrides[section]`` is a mapping containing ``name``.
    """
    section_values = overrides.get(section, {})
    return isinstance(section_values, dict) and name in section_values


def _parameter_names(section: dict[str, Any]) -> list[str]:
    """Infer model family names from node-count keys.

    Parameters
    ----------
    section : dict
        Model configuration section containing keys such as ``n_tau_eff``.

    Returns
    -------
    list of str
        Names with the leading ``"n_"`` removed, in mapping iteration order.
    """

    return [name[2:] for name in section if name.startswith("n_")]


def _organize_config(config: dict[str, Any]) -> dict[str, Any]:
    """Order top-level CM2026 options by their configured role.

    Parameters
    ----------
    config : dict
        Complete CM2026 configuration mapping.

    Returns
    -------
    dict
        New mapping ordered according to ``_CONFIG_GROUPS``.

    Raises
    ------
    ValueError
        If a top-level option is absent from all configuration groups.
    """

    organized = {}
    for _, names in _CONFIG_GROUPS:
        for name in names:
            if name in config:
                organized[name] = config[name]

    missing = config.keys() - organized.keys()
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"CM2026 options are missing a configuration group: {names}")
    return organized
