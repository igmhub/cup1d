"""T7: compiled residuals, automatic Jacobians and Gauss--Newton curvature."""

import json
from pathlib import Path

import numpy as np
import pytest

from cup1d import Analysis, Args
from cup1d.inference.minimize import lbfgsb_minimize, least_squares_minimize
from cup1d.numerics.minimize import CompiledResiduals, gauss_newton_hessian

REFERENCE = Path(__file__).parents[1] / "scripts/validation/jax/t0_reference.json"
pytestmark = pytest.mark.external_model


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=str(tmp_path_factory.mktemp("t7")), create_output=False)
    return jax, analysis, CompiledResiduals(analysis.like)


def test_residuals_jacobian_and_short_least_squares(baseline):
    jax, analysis, compiled = baseline
    fitter, like = analysis.fitter, analysis.like
    blocks = like.whitening_blocks()
    manifest = json.loads(REFERENCE.read_text())
    for point in manifest["reference_points"]:
        cube = np.asarray(point["cube"])
        expected = like.whitened_residuals(fitter.parameters_from_sampling_point(cube), blocks)
        actual = compiled.residuals(cube)
        if expected is None:
            assert actual is None, point["name"]
            assert np.all(compiled.jacobian(cube) == 0)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    u = np.asarray(manifest["reference_points"][0]["cube"])
    jac = compiled.jacobian(u)
    norm = np.linalg.norm(jac)
    for i in range(len(u)):
        best = np.inf
        for step in (1e-4, 1e-5, 1e-6):
            e = np.zeros(len(u)); e[i] = step
            fd = (compiled.residuals(u + e) - compiled.residuals(u - e)) / (2 * step)
            best = min(best, np.linalg.norm(fd - jac[:, i]) / norm)
        assert best < 1e-4, (like.free_param_names[i], best)
    # a short bounded trust-region run with the automatic Jacobian
    start = np.clip(u + np.random.default_rng(7).normal(scale=0.01, size=len(u)), 0, 1)
    r0 = compiled.residuals(start)
    assert r0 is not None
    result = least_squares_minimize(compiled.residuals, start, len(r0), max_nfev=15,
                                    jac=compiled.jacobian, log=lambda *a: None)
    assert np.all((result.x >= 0) & (result.x <= 1))
    final = compiled.residuals(result.x)
    assert final is not None and np.sum(final**2) < np.sum(r0**2)
    assert np.isclose(2 * result.cost, np.sum(final**2))
    assert np.isclose(fitter.get_chi2(result.x), np.sum(final**2), rtol=1e-9)


def test_gauss_newton_against_finite_differences(baseline):
    jax, analysis, compiled = baseline
    fitter, like = analysis.fitter, analysis.like
    names = like.free_param_names
    manifest = json.loads(REFERENCE.read_text())
    cube = np.asarray(manifest["reference_points"][0]["cube"])
    square = [i for i, n in enumerate(names) if like.free_params[n]["hessian_transform"] == "square"]
    zero = cube.copy()
    lower = np.array([like.free_params[n]["min_value"] for n in names])
    width = np.array([like.free_params[n]["max_value"] for n in names]) - lower
    family = [i for i in square if names[i].rsplit("_", 1)[0] == names[square[0]].rsplit("_", 1)[0]]
    zero[family] = -lower[family] / width[family]  # every node of one squared amplitude at 0
    keep = np.setdiff1d(np.arange(len(names)), family)
    for label, point in (("generic", cube), ("null", zero)):
        fitter.mle_cube = point
        attribute = getattr(fitter, "compiled_residuals", None)
        fitter.compiled_residuals = None
        reference = fitter._gauss_newton_hessian(1e-4)
        fitter.compiled_residuals = compiled
        automatic = fitter._gauss_newton_hessian(1e-4)
        fitter.compiled_residuals = attribute
        assert np.allclose(automatic, automatic.T)
        # at the null the family sits on its lower prior edge (cube 0): the
        # existing estimator takes an inward one-sided difference of an even
        # function there, a spurious O(step) slope; the exact curvature is 0
        rows = np.arange(len(names)) if label == "generic" else keep
        ref, aut = reference[np.ix_(rows, rows)], automatic[np.ix_(rows, rows)]
        diag = np.diag(ref)
        scale = np.sqrt(np.outer(diag, diag)) + 1e-6 * diag.max()
        assert np.max(np.abs(aut - ref) / scale) < 1e-3, label
        err = lambda h: np.sqrt(np.diag(np.linalg.inv(h + 12.0 * np.eye(len(h)))))
        np.testing.assert_allclose(err(automatic)[rows], err(reference)[rows], rtol=1e-3)
        if label == "null":
            assert np.all(zero[family] == 0)
            assert np.all(automatic[family] == 0) and np.all(automatic[:, family] == 0)
            assert 0 < np.max(np.diag(reference)[family]) < 1e-5 * diag.max()
    # at a null squared amplitude (zero up to cube->physical rounding) its
    # model derivative vanishes
    fitter.mle_cube = zero
    assert len(family) == 2 and np.all(np.abs(lower[family] + width[family] * zero[family]) < 1e-15)
    jac = compiled.prediction_jacobians(zero, list(like.joint_keys))
    for j in jac:
        assert np.max(np.abs(j[:, family])) <= 1e-12 * np.max(np.abs(j))
    joint = gauss_newton_hessian(fitter, compiled, joint=True)
    assert np.all(np.isfinite(joint))


def test_lbfgsb_gradient_and_short_run(baseline):
    jax, analysis, compiled = baseline
    fitter = analysis.fitter
    manifest = json.loads(REFERENCE.read_text())
    u = np.asarray(manifest["reference_points"][0]["cube"])
    r, jac = compiled.residuals(u), compiled.jacobian(u)
    value, grad = compiled.cost_and_gradient(u)
    assert np.isclose(value, 0.5 * np.sum(r**2), rtol=1e-12)
    # reverse-mode gradient = J^T r from the forward-mode Jacobian
    np.testing.assert_allclose(grad, jac.T @ r, rtol=1e-8, atol=1e-8 * np.abs(grad).max())
    index = np.arange(5, 15)
    value_sub, grad_sub = compiled.cost_and_gradient(u[index], base=u, index=index)
    assert np.isclose(value_sub, value) and np.allclose(grad_sub, grad[index])
    for point in manifest["reference_points"]:
        if compiled.residuals(np.asarray(point["cube"])) is None:
            assert compiled.cost_and_gradient(np.asarray(point["cube"])) == (None, None), point["name"]
    start = np.clip(u + np.random.default_rng(7).normal(scale=0.01, size=len(u)), 0, 1)
    r0 = compiled.residuals(start)
    result = lbfgsb_minimize(compiled.cost_and_gradient, start, compiled.n_residuals, maxiter=30,
                             log=lambda *a: None)
    assert np.all((result.x >= 0) & (result.x <= 1))
    final = compiled.residuals(result.x)
    assert final is not None and np.sum(final**2) < np.sum(r0**2)
    assert np.isclose(2 * result.fun, np.sum(final**2))
    assert np.isclose(fitter.get_chi2(result.x), np.sum(final**2), rtol=1e-9)
