"""Immutable arrays and a joint Gaussian contract for numerical backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from collections.abc import Mapping

from .backend import Backend


@dataclass(frozen=True)
class JointGaussianPrepared:
    """Fixed joint-data order and cube-to-physical transform."""

    names: tuple[str, ...]
    lower: object
    width: object
    data_labels: tuple[str, ...]
    sizes: tuple[int, ...]
    data: object
    inverse_cov: object
    design: object
    offset: object
    prior_mean: object
    prior_sigma: object


def values_from_named(names, point):
    """Convert a public physical parameter mapping to one ordered host array."""
    if not isinstance(point, Mapping):
        raise TypeError("named physical point must be a mapping")
    return np.asarray([
        point[name]["value"] if isinstance(point[name], Mapping) else point[name]
        for name in names
    ], dtype=np.float64)


def named_from_values(names, values):
    """Restore a scalar physical point outside compiled numerical calls."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(names),):
        raise ValueError("physical value array must match parameter names")
    return dict(zip(names, array.tolist()))


def build_joint_gaussian(*, backend: Backend, names, lower, upper, data_labels,
                         data_parts, covariance, design, offset=None,
                         prior_mean=None, prior_sigma=None):
    """Build a scalar/batch evaluator with strict support and joint covariance.

    This synthetic linear predictor exercises the array boundary that the
    physical forward model will use in T6. It is not the DR1+hires model.
    """
    names, labels = tuple(names), tuple(data_labels)
    parts = [np.asarray(part, dtype=float).reshape(-1) for part in data_parts]
    sizes = tuple(len(part) for part in parts)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    data = np.concatenate(parts)
    covariance = np.asarray(covariance, dtype=float)
    design = np.asarray(design, dtype=float)
    offset = np.zeros(len(data)) if offset is None else np.asarray(offset, dtype=float)
    prior_mean = np.zeros(len(names)) if prior_mean is None else np.asarray(prior_mean, dtype=float)
    prior_sigma = np.full(len(names), np.inf) if prior_sigma is None else np.asarray(prior_sigma, dtype=float)
    if len(labels) != len(parts) or lower.shape != (len(names),) or upper.shape != lower.shape:
        raise ValueError("label, data, and parameter dimensions must agree")
    if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(upper <= lower):
        raise ValueError("parameter bounds must be finite and ordered")
    if covariance.shape != (len(data), len(data)) or not np.allclose(covariance, covariance.T):
        raise ValueError("joint covariance has the wrong shape or is asymmetric")
    np.linalg.cholesky(covariance)
    if design.shape != (len(data), len(names)) or offset.shape != data.shape:
        raise ValueError("design or offset has the wrong shape")
    if prior_mean.shape != lower.shape or prior_sigma.shape != lower.shape or np.any(prior_sigma <= 0):
        raise ValueError("prior arrays have incompatible shapes or widths")
    xp = backend.xp
    def frozen(values):
        if backend.name == "jax":
            return xp.asarray(values)
        array = np.array(values, dtype=np.float64, copy=True)
        array.setflags(write=False)
        return array
    prepared = JointGaussianPrepared(
        names, frozen(lower), frozen(upper - lower), labels, sizes,
        frozen(data), frozen(np.linalg.inv(covariance)),
        frozen(design), frozen(offset), frozen(prior_mean),
        frozen(prior_sigma),
    )

    def diagnostics(cube):
        u = xp.asarray(cube)
        if u.shape[-1] != len(names):
            raise ValueError("last cube axis must match parameter count")
        physical = prepared.lower + prepared.width * u
        prediction = xp.matmul(physical, prepared.design.T) + prepared.offset
        residual = prediction - prepared.data
        support = xp.all((u >= 0) & (u <= 1) & xp.isfinite(u), axis=-1)
        chi2 = xp.einsum("...i,ij,...j->...", residual, prepared.inverse_cov, residual)
        prior = -0.5 * xp.sum(((physical - prepared.prior_mean) / prepared.prior_sigma) ** 2, axis=-1)
        return {"prediction": prediction, "residual": residual, "support": support,
                "chi2": chi2, "log_prior": prior}

    def log_density(cube):
        result = diagnostics(cube)
        return xp.where(result["support"], -0.5 * result["chi2"] + result["log_prior"], -xp.inf)

    return prepared, diagnostics, log_density
