"""The JAX likelihood gives the NumPy chi2 of the DR1+hires baseline."""

import numpy as np
import pytest

from cup1d import Analysis, Args

pytestmark = pytest.mark.external_model

# Independently reconstructed Karaçaylı+22 bin edges shift the reference
# from 802.6034802248378 at the same initial conditions.
BASELINE_CHI2 = 803.2593289158941


def test_jax_chi2_equals_numpy_baseline(tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from cup1d.numerics import get_backend
    from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=str(tmp_path), create_output=False)
    cube = analysis.fitter.sampling_point_from_parameters()
    chi2_numpy = analysis.fitter.get_chi2(cube)
    backend = get_backend("jax")
    evaluate, to_physical = build_log_density(prepare_likelihood(analysis.like, backend), backend)
    out = jax.jit(lambda u: evaluate(to_physical(u)))(cube)
    assert bool(out["support"][0])
    assert chi2_numpy == pytest.approx(BASELINE_CHI2, rel=1e-12)
    assert float(out["chi2"][0]) == pytest.approx(chi2_numpy, rel=1e-10)


FORECAST = "configs/forecasts/DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_dr1cont.yaml"


def test_jax_chi2_equals_numpy_forecast(tmp_path):
    """Forecasts (``forecast_<label>`` data, fiducial cosmology mpg_central) run on JAX too."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from cup1d.numerics import get_backend, validate_jax_baseline
    from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

    args = Args.from_yaml(FORECAST, verbose=False)
    validate_jax_baseline(args)
    args.numerical_backend = "numpy"
    analysis = Analysis(args, out_folder=str(tmp_path), create_output=False)
    backend = get_backend("jax")
    evaluate, to_physical = build_log_density(prepare_likelihood(analysis.like, backend), backend)
    f = jax.jit(lambda u: evaluate(to_physical(u)))
    centre = analysis.fitter.sampling_point_from_parameters()
    for shift in (0.0, 0.03, -0.03):
        cube = np.clip(centre + shift, 0, 1)
        out = f(cube)
        assert bool(out["support"][0])
        assert float(out["chi2"][0]) == pytest.approx(analysis.fitter.get_chi2(cube), rel=1e-10)


SOFT = "configs/hires/variations/DESI_only_lace_mpg.yaml"  # the baseline: exp_soft HCD amplitudes


def test_jax_chi2_equals_numpy_soft_floor(tmp_path):
    """HCD amplitudes in ln(A + A0) (``exp_soft``, A0 per family from ``HCD_dampX_soft_floor``): lower bound
    ln A0, same chi2 on both backends, A = 0 allowed."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from cup1d.numerics import get_backend, validate_jax_baseline
    from cup1d.numerics.likelihood import build_log_density, prepare_likelihood
    from cup1d.utils.otypes import soft_floor

    args = Args.from_yaml(SOFT, verbose=False)
    validate_jax_baseline(args)
    args.numerical_backend = "numpy"
    analysis = Analysis(args, out_folder=str(tmp_path), create_output=False)
    names = list(analysis.like.free_params)
    hcd = [i for i, n in enumerate(names) if n.startswith("HCD_damp")]
    floors = {names[i]: soft_floor(args.fid_cont, names[i].rsplit("_", 1)[0]) for i in hcd}
    assert len(set(floors.values())) > 1  # the baseline floors differ between families (LLS vs DLAs)
    for i in hcd:
        assert analysis.like.free_params[names[i]]["min_value"] == pytest.approx(np.log(floors[names[i]]))
    backend = get_backend("jax")
    evaluate, to_physical = build_log_density(prepare_likelihood(analysis.like, backend), backend)
    f = jax.jit(lambda u: evaluate(to_physical(u)))
    centre = analysis.fitter.sampling_point_from_parameters()
    points = [centre]
    for value in (0.3, 1e-9):  # A ~ 4e-3 ... 0.1, and A ~ 0
        cube = centre.copy()
        cube[hcd] = value
        points.append(cube)
    for cube in points:
        out = f(cube)
        assert bool(out["support"][0])
        assert float(out["chi2"][0]) == pytest.approx(analysis.fitter.get_chi2(cube), rel=1e-10)
