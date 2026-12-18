"""JAX likelihood with the Nyx IC correction, and the derived quantities of a chain (JAX = NumPy)."""

import numpy as np
import pytest

from cup1d import Analysis, Args

pytestmark = pytest.mark.external_model

NYX = "configs/mocks/nyx_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml"


def _analysis(tmp_path, ic_correction):
    args = Args.from_yaml(NYX, verbose=False)
    args.ic_correction = ic_correction
    args.numerical_backend = "numpy"
    return Analysis(args, out_folder=str(tmp_path), create_output=False)


def _jax_chi2(analysis, cube):
    import jax

    from cup1d.numerics import get_backend
    from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

    backend = get_backend("jax")
    evaluate, to_physical = build_log_density(prepare_likelihood(analysis.like, backend), backend)
    return float(jax.jit(lambda u: evaluate(to_physical(u)))(cube)["chi2"][0])


def test_jax_ic_correction_equals_numpy(tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    with_ic = _analysis(tmp_path / "ic", True)
    cube = with_ic.fitter.sampling_point_from_parameters()
    chi2_ic = with_ic.fitter.get_chi2(cube)
    assert _jax_chi2(with_ic, cube) == pytest.approx(chi2_ic, rel=1e-10)
    without = _analysis(tmp_path / "noic", False)
    assert abs(without.fitter.get_chi2(cube) - chi2_ic) > 1e-3  # the factor is applied


def test_derived_quantities_jax_equals_numpy(tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from cup1d.inference.derived import derived_quantities, star_blobs
    from cup1d.numerics.minimize import CompiledResiduals

    analysis = _analysis(tmp_path, False)
    fitter = analysis.fitter
    rng = np.random.default_rng(0)
    centre = fitter.sampling_point_from_parameters()
    chain = np.clip(centre + 0.01 * rng.normal(size=(3, 4, len(centre))), 0.01, 0.99)
    numpy_out = derived_quantities(fitter, chain, log=lambda *a: None)
    fitter.compiled_residuals = CompiledResiduals(analysis.like)
    jax_out = derived_quantities(fitter, chain, log=lambda *a: None)
    assert list(numpy_out["arinyo_labels"]) == list(jax_out["arinyo_labels"])
    np.testing.assert_allclose(numpy_out["z"], jax_out["z"])
    assert set(numpy_out) == set(jax_out)
    for name in ("z_ref", "growth_rate", "growth_rate_ref"):
        np.testing.assert_allclose(jax_out[name], numpy_out[name], rtol=1e-10, err_msg=name)
    np.testing.assert_allclose(jax_out["z_ref"], [2.33])
    for name in numpy_out:
        if name in ("z", "z_ref", "growth_rate", "growth_rate_ref", "arinyo_labels"):
            continue
        assert numpy_out[name].shape == jax_out[name].shape == (3, 4) + numpy_out[name].shape[2:]
        np.testing.assert_allclose(jax_out[name], numpy_out[name], rtol=2e-5, err_msg=name)
    for name in ("bias", "bias_eta", "q1", "kp", "beta", "bias_ref", "bias_eta_ref", "beta_ref", "mF_ref"):
        assert name in jax_out
    # beta = bias_eta f / bias; the reference redshift lies between the first two data redshifts
    np.testing.assert_allclose(jax_out["beta"], jax_out["bias_eta"] * jax_out["growth_rate"] / jax_out["bias"],
                               rtol=1e-5)
    assert jax_out["z"][0] < 2.33 < jax_out["z"][1]
    lo, hi = np.sort(np.stack([jax_out["bias"][..., 0], jax_out["bias"][..., 1]]), axis=0)
    assert np.all((jax_out["bias_ref"][..., 0] >= lo - 1e-3) & (jax_out["bias_ref"][..., 0] <= hi + 1e-3))
    blobs = star_blobs(jax_out)
    assert blobs.dtype.names[:2] == ("Delta2_star", "n_star") and blobs.shape == (3, 4)
