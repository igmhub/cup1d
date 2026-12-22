"""YAML-based analysis arguments."""

import os
from copy import deepcopy
from pathlib import Path

import numpy as np
from lace.configuration import NYX_FILE_STEM


_TRAINING_SETS = {
    "lace_mpg": "Cabayol23_fixp3d",
    "lace_nyx": NYX_FILE_STEM,
    "CH24_mpgcen_gpr": "Cabayol23_fixp3d",
    "CH24_nyxcen_gpr": NYX_FILE_STEM,
    # the Arinyo model reuses forest_mpg_gp's training suite (cosmology priors)
    "arinyo_direct": "Cabayol23_fixp3d",
}


def get_training_set(emulator_label):
    """Return the training archive selected by an emulator label.

    Parameters
    ----------
    emulator_label : str
        Public cup1d alias or underlying emulator label. Known LaCE aliases
        map to their explicit archive; unknown labels use the ``"mpg"``
        substring heuristic.

    Returns
    -------
    str
        Archive label. Unknown MPG-like labels select ``"Cabayol23_fixp3d"`` (the
        Cabayol23 post-processing with the corrected P3D; P1D and IGM
        parameters are identical to ``"Cabayol23"``) and
        all other labels select ``"Pedersen21"``.
    """

    return _TRAINING_SETS.get(
        emulator_label,
        "Cabayol23_fixp3d" if "mpg" in emulator_label else "Pedersen21",
    )


def _has_synthetic_label(data_label):
    """Whether a ``data_label`` value (str or list) has a mock/forecast label."""
    from cup1d.p1ds.factory import is_synthetic_data_label

    if data_label is None:
        return False
    labels = [data_label] if isinstance(data_label, str) else list(data_label)
    return any(is_synthetic_data_label(str(label)) for label in labels)


def run_kind(synthetic, data_label=None):
    """Kind of run, which selects the defaults layers (:data:`cup1d.configuration.cm2026.RUN_KINDS`).

    Parameters
    ----------
    synthetic : bool or str
        False: real data. A kind ("data", "forecast", "mock"): that kind. True: from the labels.
    data_label : str or list of str, optional
        With ``synthetic=True``: forecasts if every label is a forecast (``forecast_<reference>``),
        simulation mocks otherwise.

    Returns
    -------
    str
        ``"data"``, ``"forecast"`` or ``"mock"``.
    """
    if isinstance(synthetic, str):
        return synthetic
    if not synthetic:
        return "data"
    labels = [] if data_label is None else ([data_label] if isinstance(data_label, str) else list(data_label))
    if labels and all(str(label).split("@")[0].startswith("forecast") for label in labels):
        return "forecast"
    return "mock"


# metal amplitudes whose tables (flat_priors, fiducial_values) are in
# ln(amplitude); with otype: square their defaults are derived from them
LOG_AMPLITUDE_FAMILIES = ("f_Lya_SiIII", "f_Lya_SiII", "f_SiIIa_SiIIb")


class Args:
    """Analysis arguments resolved from CM2026 defaults and YAML overrides.

    Every analysis choice originates in YAML: the CM2026 defaults file
    (``configs/cm2026/cm2026_defaults.yaml``, or the synthetic one) merged
    with the user's overrides. This includes the modelling tables of each
    model section (``fiducial_values``, ``fixed_values``, ``flat_priors``,
    ``const_otype_defaults``) and the broad cosmological prior limits
    (``cosmo_priors``).
    """

    # Every modelling table (flat priors, fiducial and null values, linear-otype
    # defaults, cosmological prior limits) comes from the defaults YAML:
    # ``fid_igm``/``fid_cont``/``fid_syst`` keys ``fiducial_values``,
    # ``fixed_values``, ``flat_priors`` and ``const_otype_defaults``, and the
    # top-level ``cosmo_priors``. Args holds no physics tables.
    _TABLE_KEYS = ("fiducial_values", "fixed_values", "flat_priors", "const_otype_defaults")

    def __init__(self, synthetic=False, **options):
        """Resolve CM2026 defaults and programmatic overrides.

        Parameters
        ----------
        synthetic : bool, default=False
            Select synthetic-data rather than observational CM2026 defaults.
        **options
            Nested configuration overrides using the same keys as the CM2026
            YAML. Values are merged with defaults and normalized to runtime
            array types.

        Notes
        -----
        This constructor does not read a YAML file. Use :meth:`from_yaml` or
        :meth:`from_variation` for file-backed configurations.
        """
        from cup1d.configuration.loader import (
            apply_overrides,
            rename_legacy_keys,
            restore_runtime_types,
        )
        from cup1d.configuration import (
            make_cm2026_defaults,
            update_cm2026_derived,
        )

        # Set by _from_overrides, whose options are an already-resolved
        # configuration including derived keys; unknown keys were checked then.
        warn_unknown = not options.pop("_resolved", False)
        frozen = options.pop("_frozen", False)
        options = rename_legacy_keys(options)
        # kind of run: general defaults plus the layers of that kind (forecast, mock)
        self.run_kind = run_kind(synthetic, options.get("data_label"))
        self.synthetic = self.run_kind != "data"
        defaults = make_cm2026_defaults(self.run_kind)
        if frozen:
            # Backfill new top-level settings. Preserve saved nested mappings,
            # including deliberately empty dictionaries.
            config = {**defaults, **options}
        else:
            config = apply_overrides(
                defaults, options, verbose=False, warn_unknown=warn_unknown
            )
            config = update_cm2026_derived(config, options)
        # complete settings before the runtime derivations below, for to_config
        self._resolved_config = deepcopy(config)
        config = restore_runtime_types(config)
        for name, value in config.items():
            setattr(self, name, value)
        if self.file_ic is not None and not os.path.isabs(self.file_ic):
            self.file_ic = os.path.join(self.path_ic, self.file_ic)
        self.training_set = get_training_set(self.emulator_label)
        # parameter layout: the families configured (``n_<family>``) in each
        # section, in YAML order, with their null values
        self.cont_params = self._families(self.fid_cont)
        self.syst_params = self._families(self.fid_syst)
        # Arinyo coefficient families (emulator_label: arinyo_direct; cup1d.models.arinyo)
        self.arinyo_params = [key[2:] for key in self.fid_arinyo if key.startswith("n_")]
        # nodes and covariance factors are derived by update_cm2026_derived
        self.cov_factor["z"] = np.asarray(self.cov_factor["z"], dtype=float)
        self._set_fiducial_values()
        self._set_contaminant_priors()

    @staticmethod
    def _families(section):
        """Return ``{family: [0, null value]}`` for the families of a section.

        Parameters
        ----------
        section : dict
            ``fid_cont`` or ``fid_syst``: families are the names of its
            ``n_<family>`` keys, in order.

        Returns
        -------
        dict
        """
        fixed = section.get("fixed_values", {})
        return {key[2:]: [0, fixed.get(key[2:], 0.0)] for key in section if key.startswith("n_")}

    # settings derived from the machine, re-derived wherever a configuration is read
    _MACHINE_KEYS = ("path_ic",)

    def to_config(self):
        """Return the complete resolved settings as a plain YAML-ready mapping.

        Returns
        -------
        dict
            Every setting (CM2026 defaults merged with the overrides), with
            NumPy values converted to Python ones and machine-derived paths
            (:attr:`_MACHINE_KEYS`) left out. :meth:`from_yaml` of this
            mapping reproduces the same arguments, independently of later
            changes to the CM2026 defaults.
        """

        def plain(value):
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            if isinstance(value, np.ndarray):
                return plain(value.tolist())
            if isinstance(value, np.generic):
                return value.item()
            return value

        return {key: plain(value) for key, value in self._resolved_config.items()
                if key not in self._MACHINE_KEYS}

    def config_fingerprint(self):
        """Return a stable hash of the complete resolved settings.

        Returns
        -------
        str
            SHA-256 hex digest of :meth:`to_config` (machine-derived paths
            excluded) serialized as canonical JSON (sorted keys). Two
            configurations have the same fingerprint if and only if they
            resolve to the same settings, so a copy of it detects any change
            of the YAML or of the CM2026 defaults (e.g. the Cobaya
            configurations generated by lya_interface store it).
        """
        import hashlib
        import json

        text = json.dumps(self.to_config(), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def write_yaml(self, filename, header=""):
        """Freeze the complete resolved settings in a YAML file.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output file, readable with :meth:`from_yaml`.
        header : str, default=""
            Comment lines written at the top (without ``#``).

        Returns
        -------
        pathlib.Path
        """
        import yaml

        path = Path(filename).expanduser()
        comments = "".join(f"# {line}\n" for line in header.splitlines())
        path.write_text(comments + yaml.safe_dump(self.to_config(), sort_keys=False))
        return path

    def _set_fiducial_values(self):
        """Create internal model reference values from the parameter layout.

        A family without an explicit value in its section takes its
        ``fiducial_values`` entry when it has free nodes and its
        ``fixed_values`` entry otherwise (``const_otype_defaults`` for linear
        histories).
        """

        sections = {"fid_igm": self.igm_params, "fid_cont": self.cont_params, "fid_syst": self.syst_params}
        for section, names in sections.items():
            values = getattr(self, section)
            fiducials = values.get("fiducial_values", {})
            fixed = values.get("fixed_values", {})
            for name in names:
                n_nodes = values.get(f"n_{name}", 0)
                if name in values:
                    self._preserve_configured_fiducial_values(
                        values, name, n_nodes
                    )
                    continue
                linear = self._const_otype_defaults(values, name)
                if linear is not None:
                    reference = linear["fiducial"] if n_nodes > 0 else linear["fixed"]
                else:
                    table, label = (fiducials, "fiducial_values") if n_nodes > 0 else (fixed, "fixed_values")
                    if name not in table:
                        raise ValueError(f"{section}.{label} has no entry for {name}")
                    reference = table[name]
                if values.get(f"{name}_ztype") == "pivot":
                    values[name] = [0, reference]
                else:
                    values[name] = np.full(len(values.get(f"{name}_znodes", [])), reference)

    @staticmethod
    def _const_otype_defaults(section, name):
        """Return the linear-history defaults of ``name`` if they apply.

        Parameters
        ----------
        section : dict
            Configuration section holding ``<name>_otype`` and
            ``const_otype_defaults``.
        name : str
            Family name.

        Returns
        -------
        dict or None
            Entry of the section's ``const_otype_defaults`` (``prior``,
            ``fiducial``, ``null``) when the family is configured with
            ``otype: const`` and has linear defaults (their square roots for
            ``otype: square``), else ``None``.
        """
        otype = section.get(f"{name}_otype")
        if otype not in ("const", "square"):
            return None
        defaults = section.get("const_otype_defaults", {}).get(name)
        if otype == "square" and defaults is None and name in LOG_AMPLITUDE_FAMILIES:
            # tables in ln(amplitude): amplitude = coefficient^2, so the
            # coefficient is exp(ln_amplitude / 2); lower bound 0 (null)
            log_priors = section["flat_priors"][name]
            high = float(np.exp(log_priors[-1][1] / 2))
            return {
                "prior": [[-high, high]] * (len(log_priors) - 1) + [[0.0, high]],
                "fiducial": float(np.exp(section["fiducial_values"][name] / 2)),
                "fixed": 0.0,
            }
        if defaults is None or otype == "const":
            return defaults
        # square: the coefficient is the square root of the linear amplitude
        root = lambda x: float(np.sign(x) * np.sqrt(abs(x)))
        return {
            "prior": [[root(low), root(high)] for low, high in defaults["prior"]],
            "fiducial": root(defaults["fiducial"]),
            "fixed": root(defaults["fixed"]),
        }

    @staticmethod
    def _preserve_configured_fiducial_values(values, name, n_nodes):
        """Normalize an explicit fiducial history to its configured layout.

        Parameters
        ----------
        values : dict
            Model configuration section mutated in place.
        name : str
            Physical history name whose value is normalized.
        n_nodes : int
            Number of configured redshift nodes for interpolated histories.

        Raises
        ------
        ValueError
            If a pivot history has more than one value, or an interpolated
            history has neither one nor ``n_nodes`` values.
        """

        configured = np.asarray(values[name])
        if values.get(f"{name}_ztype") == "pivot":
            if configured.size != 1:
                raise ValueError(
                    f"Pivot parameter {name} requires one configured value"
                )
            values[name] = [0, configured.item()]
        elif configured.size == 1:
            # a fixed interp history (n_nodes = 0) stores one value (its
            # single node at z_star, cm2026.update_cm2026_derived)
            values[name] = np.full(max(n_nodes, 1), configured.item())
        elif configured.size == n_nodes:
            values[name] = configured
        else:
            raise ValueError(
                f"Configured {name} has {configured.size} values for "
                f"{n_nodes} redshift nodes"
            )

    def _set_contaminant_priors(self):
        """Resolve the contaminant flat priors and ensure they contain reference values.

        Starts from ``fid_cont.flat_priors`` of the configuration, replaced by
        ``const_otype_defaults`` for linear histories and with the lower bound
        of the logarithmic amplitudes set by ``cont_log_amp_min``; the result
        replaces ``fid_cont["flat_priors"]`` (the configured table is kept in
        :meth:`to_config`).
        """

        priors = deepcopy(self.fid_cont["flat_priors"])
        linear = set()
        for name in priors:
            defaults = self._const_otype_defaults(self.fid_cont, name)
            if defaults is not None:
                priors[name] = deepcopy(defaults["prior"])
                linear.add(name)
        log_amp_min = getattr(self, "cont_log_amp_min", None)
        if log_amp_min is not None:
            # lower bound of the logarithmic amplitudes only
            for name in ("f_Lya_SiIII", "f_Lya_SiII", "f_SiIIa_SiIIb", "HCD_damp1", "HCD_damp2", "HCD_damp3", "HCD_damp4"):
                if name not in linear:
                    priors[name][-1][0] = log_amp_min
        for name in priors:
            if name not in linear and self.fid_cont.get(f"{name}_otype") == "exp_soft":
                # soft floor: the lower bound is A = 0, i.e. ln(A0) (fid_cont.<name>_soft_floor)
                from cup1d.utils.otypes import soft_floor

                priors[name][-1][0] = float(np.log(soft_floor(self.fid_cont, name)))
        for name, bounds in priors.items():
            reference = self.fid_cont[name][-1]
            # exp_soft: the lower bound ln(A0) is A = 0 and must not move (below it A < 0)
            soft = name not in linear and self.fid_cont.get(f"{name}_otype") == "exp_soft"
            if reference < bounds[-1][0] and not soft:
                bounds[-1][0] = reference - 0.1
            if reference > bounds[-1][1]:
                bounds[-1][1] = reference + 0.1
        self.fid_cont["flat_priors"] = priors

    @classmethod
    def from_yaml(cls, filename, verbose=True, synthetic=None, **options):
        """Create resolved arguments from a CM2026-compatible YAML file.

        Parameters
        ----------
        filename : str or pathlib.Path
            YAML override file. Its resolved absolute path is retained as
            ``config_path`` on the returned object. A top-level
            ``base_config`` key names another YAML (relative to this file)
            whose overrides are applied first, so that a variation only lists
            what it changes (e.g. ``configs/hires/variations``); bases chain.
        verbose : bool, default=True
            Print resolved default and user-provided values.
        synthetic : bool, optional
            Select synthetic-data rather than observational defaults. When
            omitted, synthetic defaults are used if any ``data_label`` of the
            YAML (or ``options``) is a mock or forecast label
            (:func:`cup1d.p1ds.factory.is_synthetic_data_label`), so that
            callers such as ``scripts/data/data_sampler.py`` load mock YAMLs
            correctly.
        **options
            Programmatic overrides merged after YAML values.

        Returns
        -------
        Args
            Fully resolved analysis arguments with ``config_loader="yaml"``.
        """

        overrides = _read_with_base(filename)
        overrides = _merge_overrides(overrides, options)
        if synthetic is None:
            synthetic = _has_synthetic_label(overrides.get("data_label"))
        args = cls._from_overrides(
            overrides, verbose=verbose, synthetic=synthetic
        )
        args.config_path = str(Path(filename).expanduser().resolve())
        args.config_loader = "yaml"
        return args

    @classmethod
    def from_baseline(cls, verbose=False, synthetic=False, **options):
        """Create arguments from the canonical CM2026 baseline YAML.

        Parameters
        ----------
        verbose : bool, default=False
            Print resolved default and override values.
        synthetic : bool, default=False
            Select the synthetic default family before applying overrides.
        **options
            Programmatic CM2026 overrides.

        Returns
        -------
        Args
            Resolved baseline analysis arguments.
        """

        return cls.from_yaml(
            _cm2026_config_dir() / "cm2026_base.yaml",
            verbose=verbose,
            synthetic=synthetic,
            **options,
        )

    @classmethod
    def _from_overrides(cls, overrides, verbose=True, synthetic=False):
        """Resolve a mapping against CM2026 defaults.

        Parameters
        ----------
        overrides : dict
            Nested configuration values to merge into the selected defaults.
        verbose : bool, default=True
            Print resolved leaves and their source.
        synthetic : bool, default=False
            Select synthetic-data rather than observational defaults.

        Returns
        -------
        Args
            Fully initialized arguments with derived nodes and priors.
        """

        from cup1d.configuration.loader import (
            apply_overrides,
            print_resolved_values,
            rename_legacy_keys,
            restore_runtime_types,
        )
        from cup1d.configuration import (
            make_cm2026_defaults,
            update_cm2026_derived,
        )

        overrides = rename_legacy_keys(overrides)
        kind = run_kind(synthetic, overrides.get("data_label"))
        defaults = make_cm2026_defaults(kind)
        config = apply_overrides(defaults, overrides, verbose=False)
        config = update_cm2026_derived(config, overrides)
        config = restore_runtime_types(config)
        if verbose:
            print_resolved_values(config, overrides)
        return cls(synthetic=kind, _resolved=True, **config)

    @classmethod
    def from_variation(cls, name, verbose=False, synthetic=False, **options):
        """Create arguments by applying a CM2026 variation to the baseline.

        Parameters
        ----------
        name : str or pathlib.Path or None
            Variation name under ``configs/cm2026/variations`` or a YAML path.
            ``None`` and ``"None"`` select the baseline without a variation.
        verbose : bool, default=False
            Print resolved default and override values.
        synthetic : bool, default=False
            Select synthetic-data rather than observational defaults.
        **options
            Programmatic overrides merged after baseline and variation YAML.

        Returns
        -------
        Args
            Resolved arguments with ``config_loader="variation"`` unless no
            variation was requested.
        """

        if name in (None, "None"):
            return cls.from_baseline(
                verbose=verbose, synthetic=synthetic, **options
            )

        from cup1d.configuration.loader import read_config

        config_dir = _cm2026_config_dir()
        variation_path = Path(name).expanduser()
        if variation_path.suffix not in {".yaml", ".yml"}:
            variation_path = config_dir / "variations" / f"{name}.yaml"
        else:
            variation_path = variation_path.resolve()
        overrides = _merge_overrides(
            _read_with_base(config_dir / "cm2026_base.yaml"),
            _read_with_base(variation_path),
        )
        overrides = _merge_overrides(overrides, options)
        args = cls._from_overrides(
            overrides, verbose=verbose, synthetic=synthetic
        )
        args.config_path = str(variation_path.resolve())
        args.config_loader = "variation"
        return args


def _read_with_base(filename, _seen=None):
    """Read a YAML override file, first applying the one named by ``base_config``.

    Parameters
    ----------
    filename : str or pathlib.Path
        YAML file. Its optional top-level ``base_config`` is a YAML path,
        absolute or relative to this file's directory; that file is read the
        same way (bases chain) and this file's values are merged on top.

    Returns
    -------
    dict
        Merged overrides, without ``base_config``.

    Raises
    ------
    ValueError
        If the chain of bases contains a cycle.
    """
    from cup1d.configuration.loader import read_config

    path = Path(filename).expanduser().resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f"base_config cycle through {path}")
    seen.add(path)
    config = read_config(path)
    base = config.pop("base_config", None)
    if base is None:
        return config
    base_path = Path(base).expanduser()
    if not base_path.is_absolute():
        base_path = path.parent / base_path
    return _merge_overrides(_read_with_base(base_path, seen), config)


def _merge_overrides(base, updates):
    """Recursively merge nested override mappings.

    Parameters
    ----------
    base, updates : dict
        Base mapping and values that replace or recursively extend it.

    Returns
    -------
    dict
        Deep copy of ``base`` with ``updates`` applied. Inputs are unchanged.
    """

    merged = deepcopy(base)
    for name, value in updates.items():
        if name not in ("analytic_marg", "cov_factor_by_dataset") and isinstance(value, dict) and isinstance(merged.get(name), dict):
            merged[name] = _merge_overrides(merged[name], value)
        else:
            merged[name] = value
    return merged


def _cm2026_config_dir():
    """Return the installed repository directory containing CM2026 YAML files.

    Returns
    -------
    pathlib.Path
        ``configs/cm2026`` under the cup1d repository root.
    """

    from cup1d.utils.utils import get_path_repo

    return Path(get_path_repo("cup1d")) / "configs" / "cm2026"
