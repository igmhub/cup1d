"""T6: complete prepared log density against the NumPy Likelihood."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cup1d import Analysis, Args
from cup1d.numerics import get_backend
from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

REFERENCE = Path(__file__).parents[1] / "scripts/validation/jax/t0_reference.json"
pytestmark = pytest.mark.external_model


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=str(tmp_path_factory.mktemp("t6")), create_output=False)
    manifest = json.loads(REFERENCE.read_text())
    reference = np.array([p["cube"] for p in manifest["reference_points"]])
    rng = np.random.default_rng(6)
    n = reference.shape[1]
    # random interior points around the initial fit, a wider cloud reaching
    # the hull, and points at / just outside the flat bounds
    near = np.clip(reference[0] + rng.normal(scale=0.03, size=(10, n)), 0.0, 1.0)
    wide = np.clip(reference[0] + rng.normal(scale=0.25, size=(14, n)), 0.0, 1.0)
    edges = np.repeat(reference[:1], 4, axis=0)
    edges[0, 2], edges[1, 7], edges[2, 30], edges[3, 45] = 0.0, 1.0, -1e-9, 1.0 + 1e-9
    cubes = np.vstack([reference, near, wide, edges])
    evaluators = {}
    for name in ("numpy", "jax"):
        backend = get_backend(name)
        evaluate, to_physical = build_log_density(prepare_likelihood(analysis.like, backend), backend)
        evaluators[name] = (jax.jit(evaluate) if name == "jax" else evaluate, to_physical)
    return jax, analysis, manifest, cubes, evaluators


def _numpy_reference(analysis, cubes):
    """Legacy log posterior, blobs and support from the NumPy likelihood."""
    like = analysis.like
    names = list(like.free_params)
    lower = np.array([like.free_params[n]["min_value"] for n in names])
    width = np.array([like.free_params[n]["max_value"] for n in names]) - lower
    theta = lower + width * cubes
    rows = like.log_prob_and_blobs_batch({n: theta[:, i] for i, n in enumerate(names)})
    log_post = np.array([r[0] for r in rows])
    blobs = np.array([r[1:] for r in rows])
    return theta, log_post, blobs, log_post > like.min_log_like


def test_density_support_and_blobs_match_numpy_likelihood(baseline):
    jax, analysis, manifest, cubes, evaluators = baseline
    like = analysis.like
    theta, log_post, blobs, valid = _numpy_reference(analysis, cubes)
    assert 3 < valid.sum() < len(valid), "the test needs admitted and rejected points"
    # the frozen T0 values
    for i, point in enumerate(manifest["reference_points"]):
        if point["chi2"] is not None:
            assert abs(log_post[i] - point["log_posterior"]) < 1e-9
        else:
            assert not valid[i]
    domain = analysis.theory.training_domain
    camb = "hot-path CAMB"
    for name, (evaluate, to_physical) in evaluators.items():
        with patch("camb.CAMBparams", side_effect=AssertionError(camb)), \
             patch("camb.get_results", side_effect=AssertionError(camb)), \
             patch("camb.get_background", side_effect=AssertionError(camb)):
            batch = evaluate(to_physical(cubes))
            singles = [evaluate(to_physical(c)) for c in cubes[:6]]
        support = np.asarray(batch["support"])
        assert np.array_equal(support, valid), (name, np.flatnonzero(support != valid))
        legacy = np.asarray(batch["legacy_log_posterior"])
        np.testing.assert_allclose(legacy[valid], log_post[valid], rtol=0, atol=1e-5)
        assert np.all(legacy[~valid] == like.min_log_like)
        strict = np.asarray(batch["log_density"])
        assert np.all(np.isneginf(strict[~valid])) and np.all(np.isfinite(strict[valid]))
        np.testing.assert_allclose(strict[valid], log_post[valid], rtol=0, atol=1e-5)
        for j, label in enumerate(("Delta2_star", "n_star")):
            np.testing.assert_allclose(np.asarray(batch["legacy_blob"][label]), blobs[:, j], rtol=1e-12)
        # independent Cholesky whitening of the same joint covariance
        chi2_white = np.sum(np.asarray(batch["whitened_residual"]) ** 2, axis=1)
        np.testing.assert_allclose(chi2_white, np.asarray(batch["chi2"]), rtol=1e-10)
        # scalar evaluations equal the batch rows
        for i, single in enumerate(singles):
            np.testing.assert_allclose(np.asarray(single["chi2"])[0], np.asarray(batch["chi2"])[i], rtol=1e-12)
            assert bool(single["support"][0]) == bool(support[i])
        # hull decision against TrainingDomain at in-bounds, admissible points
        inputs = batch["emulator_inputs"]
        for i in np.flatnonzero(np.asarray(batch["in_bounds"]) & np.asarray(batch["inputs_admissible"])):
            call = {n: np.asarray(inputs[n])[i] for n in domain.hull.params}
            assert bool(batch["in_hull"][i]) == domain.inside(call, count=False)


def test_strict_density_gradients(baseline):
    jax, analysis, manifest, cubes, evaluators = baseline
    backend = get_backend("jax")
    evaluate, to_physical = build_log_density(prepare_likelihood(analysis.like, backend), backend)
    jaxpr = str(jax.make_jaxpr(lambda u: evaluate(to_physical(u))["log_density"])(cubes[:2]))
    assert "callback" not in jaxpr

    def density(u):
        return evaluate(to_physical(u))["log_density"][0]

    grad = jax.jit(jax.grad(density))
    valid_rows = [i for i, p in enumerate(manifest["reference_points"]) if p["chi2"] is not None]
    for row in valid_rows[:2]:
        u = cubes[row]
        g = np.asarray(grad(u))
        assert np.all(np.isfinite(g))
        norm = np.linalg.norm(g)
        value = jax.jit(density)
        for i in range(len(u)):
            errors = []
            for step in (1e-4, 1e-5, 1e-6):
                e = np.zeros(len(u)); e[i] = step
                fd = (float(value(u + e)) - float(value(u - e))) / (2 * step)
                errors.append(abs(fd - g[i]) / norm)
            assert min(errors) < 1e-4, (i, errors)
    # rejected rows of a batch do not contaminate gradients of admitted rows
    mixed = cubes[:8]

    def admitted_sum(u):
        out = evaluate(to_physical(u))
        return jax.numpy.sum(jax.numpy.where(out["support"], out["log_density"], 0.0))

    g = np.asarray(jax.jit(jax.grad(admitted_sum))(mixed))
    assert np.all(np.isfinite(g))
    support = np.asarray(jax.jit(evaluate)(to_physical(mixed))["support"])
    assert support.any() and not support.all()
    assert np.all(g[~support] == 0)
