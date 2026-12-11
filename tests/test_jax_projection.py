"""T5: prepared ForestFlow projection, interpolation and rebinning."""

import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cup1d import Analysis, Args
from cup1d.numerics import get_backend
from cup1d.numerics.projection import build_forward_model, prepare_forward_model
from cup1d.theory.projection import interpolate_p1d

REFERENCE = Path(__file__).parents[1] / "scripts/validation/jax/t0_reference.json"
pytestmark = pytest.mark.external_model
RTOL = 1e-9


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=str(tmp_path_factory.mktemp("t5")), create_output=False)
    manifest = json.loads(REFERENCE.read_text())
    stages = json.loads(gzip.open(str(REFERENCE) + ".stages.json.gz").read())
    names = list(analysis.like.free_params)
    points = [p for p in manifest["reference_points"] if p["chi2"] is not None]
    thetas = np.array([[analysis.fitter.parameters_from_sampling_point(np.asarray(p["cube"]))[n]
                        for n in names] for p in points])
    models = {}
    for name in ("numpy", "jax"):
        backend = get_backend(name)
        forward = build_forward_model(prepare_forward_model(analysis.like, backend), backend)
        models[name] = jax.jit(forward, static_argnames="return_p3d") if name == "jax" else forward
    return jax, analysis, points, stages, thetas, models


def _close(actual, expected, rtol=RTOL, atol=0.0):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                               rtol=rtol, atol=atol)


def test_every_stage_matches_frozen_reference(baseline):
    jax, analysis, points, stages, thetas, models = baseline
    labels = analysis.emulator.model.emulator.output_labels
    camb = "hot-path CAMB"
    for name, forward in models.items():
        with patch("camb.CAMBparams", side_effect=AssertionError(camb)), \
             patch("camb.get_results", side_effect=AssertionError(camb)), \
             patch("camb.get_background", side_effect=AssertionError(camb)):
            out = forward(thetas, return_p3d=True)
        assert np.all(np.asarray(out["p1d_valid"]))
        sample = stages["initial_global_fit"]["P3D_Mpc_sample"]
        _close(np.asarray(out["P3D_Mpc"][:1]).reshape(sample["shape"]).ravel()[:256], sample["first_256"])
        for row, point in enumerate(points):
            stage = stages[point["name"]]
            for key in ("DESIY1_QMLE3", "Karacayli2022"):
                _close(out["P1D_Mpc"][row], stage["projected_P1D_Mpc"][key][0])
                for i, label in enumerate(labels):
                    _close(np.asarray(out["arinyo"])[row, :, i], stage["Arinyo_parameters"][key][label])
                for iz in range(11):
                    _close(out["fine"][key][iz][row], stage["dataset_fine_P1D_kms"][key][iz][0])
                    _close(out["binned"][key][iz][row], point["predicted_P1D_kms"][key][iz])
            for iz in range(11):  # group P1D before the resolution of each data set
                _close(out["fine"]["Karacayli2022"][iz][row], stage["fine_observed_P1D_kms"][iz][0])
            for label, value in zip(("Delta2_star", "n_star"), point["blob"]):
                _close(out["blob"][label][row], value, rtol=1e-12)
            for label, values in point["emulator_inputs"]["DESIY1_QMLE3"].items():
                if label in out["emulator_inputs"]:
                    _close(out["emulator_inputs"][label][row], values, rtol=1e-12)


def test_spline_operator_reproduces_interpolate_p1d(baseline):
    jax, analysis, points, stages, thetas, models = baseline
    like = analysis.like
    out = models["numpy"](thetas)
    z_union, k_union, slices = like._union_emulator_grid()
    lead = like.Rebin_data.groups[0][0]
    M = analysis.theory.fid_cosmo["cosmo"].get_dkms_dMpc(z_union)
    for iz, (iu, a, b) in enumerate(slices[lead]):
        expected = interpolate_p1d(k_union[iu], out["P1D_Mpc"][:, iu] * M[iu], like.Rebin_data.k_ikms[lead][iz])
        _close(out["fine_lya"][iz], expected, rtol=1e-11)


def test_batches_permutations_and_jax_derivatives(baseline):
    jax, analysis, points, stages, thetas, models = baseline
    names = list(analysis.like.free_params)
    forward = models["jax"]
    batch = forward(thetas)
    order = np.array([2, 0, 3, 1])
    permuted = forward(thetas[order])
    for row in range(len(thetas)):
        single = models["numpy"](thetas[row])
        for key in ("DESIY1_QMLE3", "Karacayli2022"):
            for iz in range(11):
                _close(single["binned"][key][iz][0], batch["binned"][key][iz][row], rtol=1e-11)
                _close(permuted["binned"][key][iz][list(order).index(row)], batch["binned"][key][iz][row], rtol=1e-12)
    # no host callback in the compiled model
    backend = get_backend("jax")
    raw = build_forward_model(prepare_forward_model(analysis.like, backend), backend)
    jaxpr = str(jax.make_jaxpr(lambda t: raw(t)["binned"])(thetas[:1]))
    assert "callback" not in jaxpr and "pure_callback" not in jaxpr

    rng = np.random.default_rng(5)
    weights = {key: [rng.normal(size=row.shape[-1]) for row in batch["binned"][key]] for key in batch["binned"]}
    lower = np.array([analysis.like.free_params[n]["min_value"] for n in names])
    width = np.array([analysis.like.free_params[n]["max_value"] for n in names]) - lower

    def scalar(cube):
        out = forward((lower + width * cube)[None, :])
        return sum(jax.numpy.sum(out["binned"][key][iz][0] * weights[key][iz])
                   for key in weights for iz in range(len(weights[key])))

    grad = jax.jit(jax.grad(scalar))
    cube = (thetas[0] - lower) / width
    first, second = np.asarray(grad(cube)), np.asarray(grad(cube))
    assert np.all(np.isfinite(first)) and np.array_equal(first, second)
    norm = np.linalg.norm(first)
    for i in range(len(names)):
        errors = []
        for step in (1e-3, 1e-4, 1e-5):
            offset = np.zeros(len(names)); offset[i] = step
            fd = (float(scalar(cube + offset)) - float(scalar(cube - offset))) / (2 * step)
            errors.append(abs(fd - first[i]) / norm)
        assert min(errors) < 1e-4, (names[i], errors)
