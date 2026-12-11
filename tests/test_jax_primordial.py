"""T2 fixed-background As/ns checks against LaCE on the hires baseline."""

from unittest.mock import patch

import numpy as np
import pytest

from cup1d import Analysis, Args
from cup1d.numerics import get_backend, prepare_primordial, build_primordial_evaluator
from lace.cosmo.rescale_cosmology import RescaledCosmology


@pytest.mark.external_model
def test_prepared_primordial_matches_lace_and_has_finite_derivatives(tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=str(tmp_path), create_output=False)
    theory = analysis.theory
    fid = theory.fid_cosmo["cosmo"]
    point = analysis.fitter.parameters_from_sampling_point(analysis.fitter.sampling_point_from_parameters())
    # Use the exact union evaluation grids selected by the DR1+hires baseline.
    redshifts, k_ikms_rows, _ = analysis.like._union_emulator_grid()
    conversion = fid.get_dkms_dMpc(redshifts)
    k_rows = tuple(np.asarray(k) * conversion[index] for index, k in enumerate(k_ikms_rows))
    free_names = tuple(analysis.like.free_params)
    assert free_names[:2] == ("As", "ns")
    numpy_prepared = prepare_primordial(theory, redshifts, k_rows, get_backend("numpy"), free_parameter_names=free_names)
    jax_prepared = prepare_primordial(theory, redshifts, k_rows, get_backend("jax"), free_parameter_names=free_names)
    assert not numpy_prepared.fid_growth_rate.flags.writeable
    np.testing.assert_allclose(numpy_prepared.fid_growth_rate, fid.compute_growth_rate(redshifts), rtol=0, atol=0)
    np.testing.assert_allclose(jax_prepared.dkms_dMpc, numpy_prepared.dkms_dMpc, rtol=0, atol=0)
    with pytest.raises(ValueError, match="requires free cosmology"):
        prepare_primordial(theory, redshifts, k_rows, get_backend("jax"), free_parameter_names=("As", "ns", "H0"))
    numpy_eval = build_primordial_evaluator(numpy_prepared, get_backend("numpy"))
    jax_eval = jax.jit(build_primordial_evaluator(jax_prepared, get_backend("jax")))
    candidates = ((point["As"], point["ns"]), (point["As"] * 1.03, point["ns"] - 0.015))
    for As, ns in candidates:
        lace = RescaledCosmology(fid, {"As": As, "ns": ns})
        with patch("camb.CAMBparams", side_effect=AssertionError("hot-path CAMB")), \
             patch("camb.get_results", side_effect=AssertionError("hot-path CAMB")), \
             patch("camb.get_background", side_effect=AssertionError("hot-path CAMB")):
            spectra, gp, blob = numpy_eval(As, ns)
            jax_spectra, jax_gp, jax_blob = jax_eval(As, ns)
        for index, (z, k) in enumerate(zip(redshifts, k_rows)):
            reference = lace.compute_linP_Mpc(float(z), k, species="bc")
            np.testing.assert_allclose(spectra[index], reference, rtol=2e-12)
            np.testing.assert_allclose(jax_spectra[index], reference, rtol=2e-12)
            summary = lace.get_linP_Mpc_params(float(z), theory.emu_kp_Mpc, species="bc")
            for name in ("Delta2_p", "n_p", "alpha_p"):
                np.testing.assert_allclose(gp[name][index], summary[name], rtol=2e-12, atol=1e-12)
                np.testing.assert_allclose(jax_gp[name][index], summary[name], rtol=2e-12, atol=1e-12)
        reference_star = lace.get_linP_kms_params(theory.z_star, theory.kp_kms, species="bc")
        for name in ("Delta2_star", "n_star", "alpha_star"):
            np.testing.assert_allclose(blob[name], reference_star[name], rtol=2e-12, atol=1e-12)
            np.testing.assert_allclose(jax_blob[name], reference_star[name], rtol=2e-12, atol=1e-12)
    As, ns = candidates[0]
    def scalar(theta):
        spectra, gp, blob = jax_eval(theta[0] * 1e-9, theta[1])
        return spectra[0][3] + gp["Delta2_p"][0] + blob["Delta2_star"]
    theta = np.array([As * 1e9, ns])
    gradient = np.asarray(jax.grad(scalar)(theta))
    finite = []
    for index, step in enumerate((1e-5, 1e-5)):
        offset = np.eye(2)[index] * step
        finite.append((float(scalar(theta + offset)) - float(scalar(theta - offset))) / (2 * step))
    np.testing.assert_allclose(gradient, finite, rtol=1e-7, atol=1e-7)
    assert np.all(np.isfinite(gradient))
    As_batch = np.array([item[0] for item in candidates])
    ns_batch = np.array([item[1] for item in candidates])
    spectra_batch, gp_batch, blob_batch = jax_eval(As_batch, ns_batch)
    assert spectra_batch[0].shape == (2, len(k_rows[0]))
    assert spectra_batch[1].shape == (2, len(k_rows[1]))
    assert gp_batch["Delta2_p"].shape == (2, len(redshifts))
    assert blob_batch["Delta2_star"].shape == (2,)
