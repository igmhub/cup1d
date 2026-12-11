"""Per-analysis NumPy and optional JAX numerical contracts."""

from .backend import Backend, get_backend, validate_jax_baseline
from .prepared import JointGaussianPrepared, build_joint_gaussian, values_from_named, named_from_values
from .cosmology import PreparedPrimordial, prepare_primordial, build_primordial_evaluator

__all__ = ["Backend", "get_backend", "validate_jax_baseline", "JointGaussianPrepared", "build_joint_gaussian", "values_from_named", "named_from_values", "PreparedPrimordial", "prepare_primordial", "build_primordial_evaluator"]
