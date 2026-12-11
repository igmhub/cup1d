"""T4: prepared IGM histories and observation model against the cup1d classes."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from cup1d import Analysis, Args
from cup1d.models.observation import apply_observation_model, apply_resolution, dataset_nuisance, without_resolution
from cup1d.numerics import get_backend
from cup1d.numerics.observation import build_observation_evaluator, prepare_observation

REFERENCE = Path(__file__).parents[1] / "scripts/validation/jax/t0_reference.json"
pytestmark = pytest.mark.external_model


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=str(tmp_path_factory.mktemp("t4")), create_output=False)
    return jax, analysis


def _points(analysis):
    fitter, like = analysis.fitter, analysis.like
    names = list(like.free_params)
    manifest = json.loads(REFERENCE.read_text())
    cubes = [np.asarray(p["cube"]) for p in manifest["reference_points"] if p["chi2"] is not None]
    rng = np.random.default_rng(4)
    cubes.append(np.clip(cubes[0] + rng.normal(scale=0.05, size=len(names)), 0.01, 0.99))
    thetas = np.array([[fitter.parameters_from_sampling_point(c)[n] for n in names] for c in cubes])
    return names, cubes, thetas


def _columns(names, thetas):
    return {name: thetas[:, i].copy() for i, name in enumerate(names)}


def _assert_rows(actual, expected, rtol=1e-12, atol=1e-14):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(np.asarray(a), np.asarray(e), rtol=rtol, atol=atol)


def test_histories_and_contaminants_match_classes(baseline):
    jax, analysis = baseline
    like, theory = analysis.like, analysis.theory
    names, cubes, thetas = _points(analysis)
    columns = _columns(names, thetas)
    for backend_name in ("numpy", "jax"):
        backend = get_backend(backend_name)
        prepared = prepare_observation(like, backend)
        igm, contaminants, observe, resolution = build_observation_evaluator(prepared, backend)
        if backend_name == "jax":
            igm, contaminants, observe, resolution = (jax.jit(f) for f in (igm, contaminants, observe, resolution))
        z_union = np.asarray(prepared.z_union)
        models = theory.model_igm.models
        values = igm(thetas)
        np.testing.assert_allclose(values["tau_eff"], models["F_model"].get_tau_eff(z_union, columns), rtol=1e-13)
        np.testing.assert_allclose(values["mF"], models["F_model"].get_mean_flux(z_union, columns), rtol=1e-13)
        np.testing.assert_allclose(values["sigT_kms"], models["T_model"].get_sigT_kms(z_union, columns), rtol=1e-13)
        np.testing.assert_allclose(values["gamma"], models["T_model"].get_gamma(z_union, columns), rtol=1e-13)
        np.testing.assert_allclose(values["kF_kms"], models["P_model"].get_kF_kms(z_union, columns), rtol=1e-13)
        # frozen T0 stage histories at the admitted reference points
        stages = json.loads(gzip.open(str(REFERENCE) + ".stages.json.gz").read())
        manifest = json.loads(REFERENCE.read_text())
        admitted = [p["name"] for p in manifest["reference_points"] if p["chi2"] is not None]
        for row, name in enumerate(admitted):
            for key in ("mF", "sigT_kms", "gamma", "kF_kms"):
                np.testing.assert_allclose(values[key][row], stages[name]["IGM_histories"][key], rtol=1e-12)

        z_fine, k_fine = list(prepared.z_fine), [np.asarray(k) for k in prepared.k_fine]
        mF_fine = np.asarray(values["mF"])[:, list(prepared.fine_to_union)]
        reference = theory.model_cont.get_contamination(z_fine, k_fine, mF_fine, like_params=without_resolution(columns))
        terms = contaminants(thetas, values["mF"])
        for key in ("cont_mul_metals", "cont_add_metals", "cont_HCD"):
            _assert_rows(terms[key], reference[key])
        _assert_rows(resolution(thetas), theory.model_syst.get_contamination(z_fine, k_fine, like_params=columns))

        # complete observation model on a synthetic smooth P1D, against the
        # route of Likelihood._observe / _dataset_fine_p1d
        rng = np.random.default_rng(1)
        p1d = [np.exp(rng.normal(size=(len(thetas), 1))) * (1 + 50 * k[None, :]) ** -1.5 * 30 for k in k_fine]
        group, _ = apply_observation_model(theory.model_cont, theory.model_syst, z_fine, k_fine, p1d,
                                           mF_fine, None, like_params=without_resolution(columns))
        out = observe(thetas, [np.asarray(row) for row in p1d], values["mF"])
        for key in prepared.data_keys:
            own = apply_resolution(theory.model_syst, z_fine, k_fine, group,
                                   dataset_nuisance(key, columns, like.args.syst_data_labels))
            _assert_rows(out[key], own)
        assert prepared.resolution_keys == ("DESIY1_QMLE3",)
        _assert_rows(out["Karacayli2022"], group)


def test_null_square_amplitudes_and_derivatives(baseline):
    jax, analysis = baseline
    like = analysis.like
    names, cubes, thetas = _points(analysis)
    backend = get_backend("jax")
    prepared = prepare_observation(like, backend)
    igm, contaminants, observe, resolution = build_observation_evaluator(prepared, backend)
    square = [i for i, name in enumerate(names)
              if like.free_params[name]["hessian_transform"] == "square"]
    assert {names[i].rsplit("_", 1)[0] for i in square} == {
        "f_Lya_SiIII", "f_Lya_SiII", "f_SiIIa_SiIIb", "HCD_damp1", "HCD_damp2", "HCD_damp3", "HCD_damp4"}
    null = thetas[:1].copy()
    null[:, square] = 0.0
    terms = jax.jit(contaminants)(null, igm(null)["mF"])
    for iz in range(len(prepared.z_fine)):
        assert np.array_equal(np.asarray(terms["cont_mul_metals"][iz]), np.ones_like(terms["cont_mul_metals"][iz]))
        assert np.array_equal(np.asarray(terms["cont_add_metals"][iz]), np.zeros_like(terms["cont_add_metals"][iz]))
        assert np.array_equal(np.asarray(terms["cont_HCD"][iz]), np.ones_like(terms["cont_HCD"][iz]))
    # a different R_coeff changes DESI only
    k_fine = [np.asarray(k) for k in prepared.k_fine]
    p1d = [30 * (1 + 50 * k[None, :]) ** -1.5 for k in k_fine]
    moved = thetas[:1].copy()
    moved[:, [i for i, n in enumerate(names) if n.startswith("R_coeff")]] += 0.01
    a = observe(thetas[:1], p1d, igm(thetas[:1])["mF"])
    b = observe(moved, p1d, igm(moved)["mF"])
    _assert_rows(a["Karacayli2022"], b["Karacayli2022"], rtol=0, atol=0)
    assert not np.allclose(np.asarray(a["DESIY1_QMLE3"][0]), np.asarray(b["DESIY1_QMLE3"][0]))

    # derivatives of a weighted sum of the observed P1D in every free family
    weights = [np.random.default_rng(iz).normal(size=len(k)) for iz, k in enumerate(k_fine)]

    def scalar(theta):
        theta = theta[None, :]
        out = observe(theta, p1d, igm(theta)["mF"])
        return sum(jax.numpy.sum(out[key][iz][0] * weights[iz])
                   for key in out for iz in range(len(weights)))

    lower = np.array([like.free_params[n]["min_value"] for n in names])
    width = np.array([like.free_params[n]["max_value"] for n in names]) - lower
    for base in (thetas[0], np.where(np.isin(np.arange(len(names)), square), 1e-3 * width, thetas[0])):
        gradient = np.asarray(jax.jit(jax.grad(scalar))(base))
        assert np.all(np.isfinite(gradient))
        # cube-coordinate derivatives, normalized by the cube-gradient norm
        norm = np.linalg.norm(gradient * width)
        index = np.array([i for i, n in enumerate(names) if n not in ("As", "ns")])
        for i in index:
            errors = []
            for step in (1e-3, 1e-4, 1e-5, 1e-6):
                offset = np.zeros(len(names)); offset[i] = step * width[i]
                fd = (float(scalar(base + offset)) - float(scalar(base - offset))) / (2 * step)
                errors.append(abs(fd - gradient[i] * width[i]) / norm)
            assert min(errors) < 1e-4, (names[i], errors)
