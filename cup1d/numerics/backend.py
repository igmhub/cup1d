"""Bind a numerical namespace to one analysis, without a global switch."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Backend:
    name: str
    xp: object
    jit: object | None = None


def get_backend(name: str = "numpy") -> Backend:
    """Select NumPy by default; JAX requires float64 enabled before setup."""
    if name == "numpy":
        import numpy as np
        return Backend("numpy", np)
    if name != "jax":
        raise ValueError(f"unknown numerical backend {name!r}")
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as error:
        raise ImportError("JAX backend requires the optional cup1d[jax] dependency") from error
    if not jax.config.jax_enable_x64:
        raise RuntimeError("JAX float64 is required; set JAX_ENABLE_X64=1 before importing cup1d")
    enable_compilation_cache()
    return Backend("jax", jnp, jax.jit)


def enable_compilation_cache() -> None:
    """Keep compiled XLA programs on disk, so a later run of the same analysis skips compilation.

    Directory: ``$CUP1D_JAX_CACHE``, else ``$SCRATCH/cup1d_jax_cache``, else
    ``~/.cache/cup1d_jax_cache``; left alone if JAX already has one (e.g.
    ``JAX_COMPILATION_CACHE_DIR``). Entries are keyed by the program, which embeds
    the data and covariance, and by the device, so different analyses or devices
    never share them.
    """
    import os

    import jax

    if jax.config.jax_compilation_cache_dir:
        return
    path = os.environ.get("CUP1D_JAX_CACHE") or os.path.join(
        os.environ.get("SCRATCH") or os.path.expanduser("~/.cache"), "cup1d_jax_cache")
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)


def validate_jax_baseline(args) -> None:
    """Explain unsupported settings before building a baseline JAX analysis.

    Mocks and forecasts on the same measurements (``<label>@DESIY1_QMLE3``,
    ``forecast_DESIY1_QMLE3``, ...) pass: they share the data grids and
    covariance, only the data vector differs. Any fiducial cosmology passes:
    the compiled model rescales ``theory.fid_cosmo`` in As and ns (CAMB pivot
    0.05/Mpc, checked when it is prepared), as the NumPy theory does.
    """
    expected = {
        "data_label": ["DESIY1_QMLE3", "Karacayli2022"],
        "emulator_label": "forest_mpg_gp",
        "kmax_ikms": 0.07,
        "syst_data_labels": ["DESIY1_QMLE3"],
        "covariance_method": "inverse",
        "include_logdet": False,
        "emu_cov_type": "full",
        "n_k_emu": 64,
        "k_rebin_factor": 32,
        "analytic_marg": {},
        "fix_cosmo": False,
        "vary_alphas": False,
        "use_hull": True,
        "hull_reject": True,
        "hull_margin": 0.05,
        "hull_extend": {"n_p": 0.08, "Delta2_p": 0.2},
    }
    def current(name):
        value = getattr(args, name, None)
        if name == "syst_data_labels" and value is None:
            # null: the DESI data sets (cup1d.models.observation.applies_resolution)
            from cup1d.models.observation import applies_resolution

            synth_cov = getattr(args, "synth_cov_label", None)
            value = [label for label in (getattr(args, "data_label", None) or [])
                     if applies_resolution(label, None, synth_cov)]
        if name in ("data_label", "syst_data_labels") and value is not None:
            # synthetic data on the same measurements (``<mock>@DESIY1_QMLE3``):
            # same grids and covariance, only the data vector differs
            value = [str(label).split("@")[-1].removeprefix("forecast_") for label in value]
        return value

    # DESI DR1 alone (DESI_only variation) shares the DESI grids and covariance block
    # lace_mpg (LaCE GP, cup1d.numerics.lace_gp) instead of the ForestFlow projection
    allowed = {"data_label": (expected["data_label"], ["DESIY1_QMLE3"], ["Karacayli2022"]),
               "syst_data_labels": (["DESIY1_QMLE3"], []),
               # arinyo_direct: the Arinyo histories instead of the GP, no training hull
               # forest_mpg7: the seven-input GP (+ filtering scale, cup1d.numerics.filtering)
               "emulator_label": ("forest_mpg_gp", "forest_mpg7", "forest_mpg7a", "forest_mpg7b", "lace_mpg",
                                  "arinyo_direct"),
               # the DR1 paper baseline: no hull extension, no kmax cut (none binds DESI)
               "kmax_ikms": (0.07, None)}
    if getattr(args, "emulator_label", None) == "arinyo_direct":
        # no training hull: its options do not matter
        for name in ("use_hull", "hull_reject", "hull_margin", "hull_extend"):
            expected.pop(name)
        expected["use_hull"] = False
    elif getattr(args, "use_hull", True) is False:
        # an emulator without its training hull (priors only): the hull options do not matter
        for name in ("use_hull", "hull_reject", "hull_margin", "hull_extend"):
            expected.pop(name)
    if str(getattr(args, "emulator_label", "")).startswith("forest_mpg7"):
        # trial variants of the seven-input GP (e.g. forest_mpg7_opt) share forest_mpg7's numerics
        allowed["emulator_label"] = allowed["emulator_label"] + (args.emulator_label,)
    mismatches = [f"{name}={getattr(args, name, None)!r} (expected {value!r})"
                  for name, value in expected.items()
                  if name not in ("hull_extend", "analytic_marg") and current(name) not in allowed.get(name, (value,))]
    # analytic marginalization: R_coeff only (linear resolution form, checked below)
    marg = current("analytic_marg") or {}
    if not isinstance(marg, dict) or set(marg) - {"R_coeff"}:
        mismatches.append(f"analytic_marg={marg!r} (expected {{}} or {{R_coeff: sigma}})")
    # any hull extension: the JAX likelihood takes the hull equations from the domain built
    # with the configured extension (prepare_likelihood)
    extension = current("hull_extend") if "hull_extend" in expected else None
    if extension is not None and not (isinstance(extension, dict) and set(extension) <= {"n_p", "Delta2_p"}):
        mismatches.append(f"hull_extend={extension!r} (expected None or a mapping of n_p, Delta2_p)")
    projection = getattr(args, "projection", {})
    expected_projection = {"rule": "k_mu", "k_perp_min_iMpc": 1e-4,
                           "k_perp_max_iMpc": 100.0, "k_split_iMpc": 0.4,
                           "n_low": 32, "n_high": 32}
    for name, value in expected_projection.items():
        if projection.get(name) != value:
            mismatches.append(f"projection.{name}={projection.get(name)!r} (expected {value!r})")
    contamination = getattr(args, "fid_cont", {})
    for name, value in {"hcd_model_type": "new_rogers", "metal_model_type": "McDonald"}.items():
        if contamination.get(name) != value:
            mismatches.append(f"fid_cont.{name}={contamination.get(name)!r} (expected {value!r})")
    for name in ("HCD_damp1", "HCD_damp2", "HCD_damp3", "HCD_damp4",
                 "f_Lya_SiIII", "f_Lya_SiII", "f_SiIIa_SiIIb"):
        # square (A = s^2) or exp (log amplitudes, the DR1 paper): both in the prepared model
        if contamination.get(f"{name}_otype") not in ("const", "square", "exp", "exp_soft"):
            mismatches.append(f"fid_cont.{name}_otype must be 'const', 'square', 'exp' or 'exp_soft'")
    systematics = getattr(args, "fid_syst", {})
    no_resolution = not current("syst_data_labels") and not marg
    if systematics.get("R_form") not in ("exponential", "linear") or (
        systematics.get("n_R_coeff") != (0 if no_resolution else 11)
    ):
        mismatches.append("fid_syst needs 11 resolution nodes, or zero when resolution is disabled")
    if marg and systematics.get("R_form") != "linear":
        mismatches.append("analytic_marg of R_coeff needs fid_syst.R_form: linear")
    if mismatches:
        raise ValueError("JAX currently supports only the DR1+hires (or DR1) baseline with forest_mpg_gp, "
                         "forest_mpg7(a/b), arinyo_direct or lace_mpg: " + "; ".join(mismatches))
