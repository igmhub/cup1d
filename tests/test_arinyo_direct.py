"""The Arinyo model fitted directly (emulator_label: arinyo_direct).

- JAX = NumPy chi2 at two points, finite gradients;
- feeding the GP's own Arinyo coefficients (one interpolation node per data
  redshift) reproduces the forest_mpg_gp P1D of the same point exactly;
- the history model: power laws, nodes, sign of the biases, training priors.
"""

import numpy as np
import pytest

from cup1d import Analysis, Args

DIRECT = "configs/hires/variations/arinyo_direct.yaml"
FOREST = "configs/hires/hires_forestflow.yaml"


def _analysis(config, tmp_path, **changes):
    args = Args.from_yaml(config, verbose=False)
    args.numerical_backend = "numpy"
    for name, value in changes.items():
        setattr(args, name, value)
    return Analysis(args, out_folder=str(tmp_path), create_output=False)


def test_history_model():
    from cup1d.emulator.arinyo_direct import ARINYO_LABELS
    from cup1d.models.arinyo import ArinyoHistories

    pars = {"n_bias": 2, "bias_ztype": "pivot", "bias_otype": "exp",
            "n_bias_eta": 3, "bias_eta_ztype": "pivot", "bias_eta_otype": "exp",
            "n_q2": 2, "q2_ztype": "interp_lin", "q2_otype": "const", "q2_znodes": [2.2, 4.2],
            "n_kp": 3, "kp_ztype": "interp_lin", "kp_otype": "exp", "kp_znodes": [2.2, 3.0, 4.2]}
    free = ["bias_0", "bias_1", "bias_eta_0", "bias_eta_1", "bias_eta_2", "q2_0", "q2_1", "kp_0", "kp_1", "kp_2"]
    model = ArinyoHistories(free, pars)
    z = np.array([2.2, 3.0, 4.2])
    # biases negative, power law in (1+z): b(4.2)/b(3.0) = (5.2/4)^slope
    bias = model.get_arinyo("bias", z)
    assert np.all(bias < 0)
    slope = model.params["bias_1"]["value"]
    assert bias[2] / bias[1] == pytest.approx((5.2 / 4.0) ** slope)
    # quadratic term of a pivot family starts at 0
    assert model.params["bias_eta_2"]["value"] == 0.0
    # nodes: exact at the nodes; ln kp linear in z between them
    params = {"kp_0": np.log(10.0), "kp_1": np.log(14.0), "kp_2": np.log(20.0)}
    np.testing.assert_allclose(model.get_arinyo("kp", z, params), [10.0, 14.0, 20.0])
    # priors: 2x the training range contains the training range
    from cup1d.models.arinyo import load_training_arinyo

    training = load_training_arinyo()
    for name in ("q2_0", "kp_0"):
        lo, hi = model.params[name]["min_value"], model.params[name]["max_value"]
        family = name[:-2]
        row = np.interp([2.2, 4.2], training["z"], training[family][0])
        values = np.log(np.abs(row)) if family == "kp" else row
        assert lo < values.min() and hi > values.max()
    # fixed families keep one value, constant in z
    for name in set(ARINYO_LABELS) - {"bias", "bias_eta", "q2", "kp"}:
        assert np.ptp(model.get_arinyo(name, z)) == 0


@pytest.mark.external_model
def test_jax_equals_numpy(tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    analysis = _analysis(DIRECT, tmp_path)
    fitter = analysis.fitter
    assert "bias_0" in fitter.like.free_params and "tau_eff_0" not in fitter.like.free_params
    # no emulator, so no emulator covariance
    like = fitter.like
    assert all(not np.any(block) for blocks in like.cov_emu_P1D_kms.values() for block in blocks)
    assert all(not np.any(cov) for cov in like.emu_full_cov_P1D_kms.values())
    cube = fitter.sampling_point_from_parameters()
    rng = np.random.default_rng(1)
    points = [cube, np.clip(cube + 0.05 * rng.normal(size=cube.size), 0.02, 0.98)]
    chi2 = [fitter.get_chi2(point) for point in points]
    fitter.set_numerical_backend("auto")
    assert fitter.numerical_backend == "jax"
    for point, expected in zip(points, chi2):
        _, value, support = fitter.compiled_residuals.log_posterior(point)
        assert support and value == pytest.approx(expected, rel=1e-10)
    value, gradient = fitter.compiled_residuals.cost_and_gradient(points[1])
    assert value is not None and np.all(np.isfinite(gradient)) and np.any(gradient != 0)


@pytest.mark.external_model
def test_gp_arinyo_reproduces_forest_p1d(tmp_path):
    """Arinyo histories with one node per data redshift, set to the GP's values, give forest_mpg's P1D."""
    from cup1d.emulator.arinyo_direct import ARINYO_LABELS

    forest = _analysis(FOREST, tmp_path / "forest")
    like_f = forest.like
    z = np.asarray(like_f._union_emulator_grid()[0], dtype=float)
    # forest_mpg point: contaminants of the IC, IGM at the fiducial (the mean flux of
    # the metals is then the fiducial one of both theories)
    point = {name: p["value"] for name, p in like_f.free_params.items()}
    fiducial = like_f.args.fid_igm["fiducial_values"]
    for name in point:
        family = name.rsplit("_", 1)[0]
        if family in like_f.args.igm_params:
            point[name] = fiducial[family]
    emu_call = like_f.theory.get_emulator_calls(z, like_params=point, return_dkms_diMpc=False)
    gp = like_f.theory.emulator.arinyo(emu_call)

    direct_args = Args.from_yaml(DIRECT, verbose=False)
    fid_arinyo = dict(direct_args.fid_arinyo)
    for name in ARINYO_LABELS:
        fid_arinyo.update({f"n_{name}": len(z), f"{name}_ztype": "interp_lin", f"{name}_otype": "const",
                           f"{name}_znodes": z})
    fid_arinyo["flat_priors"] = {name: [[-100.0, 100.0]] for name in ARINYO_LABELS}
    # same mean flux for the metal contaminants as the forest point (its fiducial IGM)
    fid_igm = dict(direct_args.fid_igm, label_mF=like_f.args.fid_igm["label_mF"])
    direct = _analysis(DIRECT, tmp_path / "direct", fid_arinyo=fid_arinyo, fid_igm=fid_igm,
                       file_ic=like_f.args.file_ic)
    like_d = direct.like
    point_d = {name: point[name] for name in like_d.free_params if name in point}
    for name in ARINYO_LABELS:
        for i in range(len(z)):
            point_d[f"{name}_{i}"] = float(gp[name][i])
    assert set(point_d) == set(like_d.free_params)
    p_forest = like_f.get_p1d_kms(point, apply_hull=False)[0]
    p_direct = like_d.get_p1d_kms(point_d)[0]
    assert set(p_forest) == set(p_direct)
    for key in p_forest:
        for row_f, row_d in zip(p_forest[key], p_direct[key]):
            np.testing.assert_allclose(row_d, row_f, rtol=1e-10, err_msg=key)


@pytest.mark.external_model
def test_derived_quantities_jax_equals_numpy(tmp_path):
    """derived.npz of an arinyo_direct chain: the fitted coefficients, beta, z = 2.33 (JAX = NumPy)."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from cup1d.inference.derived import arinyo_samples, derived_quantities
    from cup1d.numerics.minimize import CompiledResiduals

    fitter = _analysis(DIRECT, tmp_path).fitter
    rng = np.random.default_rng(0)
    centre = fitter.sampling_point_from_parameters()
    chain = np.clip(centre + 0.01 * rng.normal(size=(2, 3, len(centre))), 0.01, 0.99)
    numpy_out = derived_quantities(fitter, chain, log=lambda *a: None)
    fitter.compiled_residuals = CompiledResiduals(fitter.like)
    jax_out = derived_quantities(fitter, chain, log=lambda *a: None)
    assert set(numpy_out) == set(jax_out)
    assert "sigT_Mpc" not in jax_out and "bias_ref" in jax_out and "beta" in jax_out
    for name, values in numpy_out.items():
        if name != "arinyo_labels":
            np.testing.assert_allclose(jax_out[name], values, rtol=2e-5, err_msg=name)
    samples = arinyo_samples(jax_out, reference=True)
    assert np.all(samples["b_delta"] < 0) and samples["b_delta"].shape == (2, 3, 1)
