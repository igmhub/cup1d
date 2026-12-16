"""The exact JAX Hessian of -ln P equals central differences of its exact gradient."""

import numpy as np
import pytest

from cup1d import Analysis, Args

pytestmark = pytest.mark.external_model


def test_exact_hessian_matches_gradient_differences(tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from cup1d.numerics.minimize import CompiledResiduals

    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=str(tmp_path), create_output=False)
    compiled = CompiledResiduals(analysis.like)
    cube = np.clip(analysis.fitter.sampling_point_from_parameters(), 0.05, 0.95)
    hessian = compiled.hessian(cube)
    np.testing.assert_allclose(hessian, hessian.T, rtol=1e-10, atol=1e-8 * np.abs(hessian).max())
    step = 1e-5
    columns = []
    for i in range(len(cube)):
        e = np.zeros(len(cube))
        e[i] = step
        columns.append((compiled.cost_and_gradient(cube + e)[1] - compiled.cost_and_gradient(cube - e)[1]) / (2 * step))
    numeric = np.column_stack(columns)
    np.testing.assert_allclose(hessian, numeric, atol=1e-4 * np.abs(hessian).max())
    # Gauss-Newton drops only the second-order residual term: same order of magnitude
    _, jac, _ = compiled._evaluate_with_jacobian(cube)
    assert np.linalg.norm(hessian - jac.T @ jac) < np.linalg.norm(hessian)
