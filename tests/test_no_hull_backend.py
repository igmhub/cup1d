"""The JAX backend accepts an emulator without its training hull and matches NumPy outside the hull."""

import os

import numpy as np
import pytest

from cup1d import Analysis, Args

CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "hires", "DR1_A_mpg7a.yaml")


def test_no_hull_jax_matches_numpy():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from cup1d.numerics import get_backend
    from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

    try:
        like = Analysis(Args.from_yaml(CONFIG, verbose=False), create_output=False).like
    except FileNotFoundError as error:
        pytest.skip(str(error))
    assert not like.theory.use_hull
    np.testing.assert_allclose(like.free_params["ns"]["min_value"], 0.84)
    theta = np.array([p["value"] for p in like.free_params.values()], dtype=float)
    low = theta.copy()
    low[list(like.free_params).index("ns")] = 0.85  # n_p below every training simulation
    points = np.array([theta, low])
    out = {}
    for name, xp in (("numpy", np), ("jax", None)):
        backend = get_backend(name)
        out[name] = build_log_density(prepare_likelihood(like, backend), backend)[0](points)
    assert np.all(np.asarray(out["jax"]["support"]))
    np.testing.assert_allclose(np.asarray(out["jax"]["chi2"]), np.asarray(out["numpy"]["chi2"]), rtol=1e-6)
