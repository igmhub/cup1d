"""T1 synthetic joint likelihood contract; no external model assets required."""

import os
import subprocess
import sys

import numpy as np
import pytest

from cup1d.numerics import (
    build_joint_gaussian, get_backend, named_from_values, validate_jax_baseline,
    values_from_named,
)


def _case(backend):
    covariance = np.array([
        [1.4, 0.1, 0.0, 0.12, 0.0],
        [0.1, 1.2, 0.04, 0.0, 0.0],
        [0.0, 0.04, 1.1, 0.02, 0.0],
        [0.12, 0.0, 0.02, 1.3, 0.03],
        [0.0, 0.0, 0.0, 0.03, 1.1],
    ])
    design = np.array([[1, 2, 0], [0, 1, 3], [2, 0, 1], [1, -1, 1], [0, 2, -1]], dtype=float)
    return build_joint_gaussian(
        backend=backend, names=("a", "b", "c"), lower=(-1, 0, 2), upper=(2, 4, 5),
        data_labels=("short", "long"), data_parts=([0.3, -0.5], [0.7, 0.1, -0.3]),
        covariance=covariance, design=design, prior_mean=(0, 2, 3),
        prior_sigma=(1.2, np.inf, 0.8),
    )


def test_numpy_joint_contract_and_bounds():
    prepared, diagnostics, log_density = _case(get_backend())
    assert prepared.sizes == (2, 3)
    assert not prepared.data.flags.writeable
    assert not prepared.inverse_cov.flags.writeable
    points = np.array([[0.2, 0.4, 0.6], [0.8, 0.5, 0.3], [1.1, 0.5, 0.5]])
    batch = np.asarray(log_density(points))
    np.testing.assert_allclose(batch[:2], [log_density(point) for point in points[:2]])
    assert np.isneginf(batch[2])
    assert diagnostics(points)["residual"].shape == (3, 5)
    assert diagnostics(points[0])["residual"].shape == (5,)


def test_jax_joint_contract_values_batches_and_gradient():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    numpy_prepared, _, numpy_value = _case(get_backend("numpy"))
    jax_prepared, diagnostics, jax_value = _case(get_backend("jax"))
    assert numpy_prepared.data_labels == jax_prepared.data_labels
    points = np.array([[0.2, 0.4, 0.6], [0.8, 0.5, 0.3], [0.45, 0.9, 0.1]])
    np.testing.assert_allclose(np.asarray(jax_value(points)), numpy_value(points), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax.jit(jax_value)(points)), numpy_value(points), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(jax_value(points)), [jax_value(point) for point in points], rtol=1e-12)
    point = points[0]
    gradient = np.asarray(jax.grad(jax_value)(point))
    epsilon = 1e-5
    finite_difference = np.array([
        (numpy_value(point + epsilon * np.eye(3)[i]) - numpy_value(point - epsilon * np.eye(3)[i])) / (2 * epsilon)
        for i in range(3)
    ])
    np.testing.assert_allclose(gradient, finite_difference, rtol=1e-8, atol=1e-8)
    assert np.all(np.isfinite(gradient))
    assert np.asarray(diagnostics(points)["support"]).shape == (3,)


def test_numpy_import_does_not_import_jax():
    environment = dict(os.environ)
    environment.pop("JAX_ENABLE_X64", None)
    script = (
        "import builtins, sys\n"
        "original = builtins.__import__\n"
        "def block_jax(name, *args, **kwargs):\n"
        "    if name == 'jax' or name.startswith('jax.'):\n"
        "        raise ImportError('JAX unavailable')\n"
        "    return original(name, *args, **kwargs)\n"
        "builtins.__import__ = block_jax\n"
        "from cup1d.numerics import get_backend\n"
        "get_backend('numpy')\n"
        "assert 'jax' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_named_parameter_boundary_preserves_order():
    names = ("a", "b", "c")
    point = {"c": 3.0, "a": {"value": 1.0}, "b": 2.0}
    values = values_from_named(names, point)
    np.testing.assert_array_equal(values, [1.0, 2.0, 3.0])
    assert named_from_values(names, values) == {"a": 1.0, "b": 2.0, "c": 3.0}


def test_unsupported_jax_baseline_setting():
    from cup1d import Args

    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    validate_jax_baseline(args)
    args.k_rebin_factor = 8
    with pytest.raises(ValueError, match="k_rebin_factor"):
        validate_jax_baseline(args)
