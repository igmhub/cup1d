"""T9: backend and sampler selection, result metadata and reloading.

Changing ``numerical_backend`` / ``sampler`` must not change scientific
settings; minimizer and NUTS results must reload (and older products without
the new fields must still load as emcee/NumPy results).
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from cup1d import Analysis, Args

pytestmark = pytest.mark.external_model
BASE = "configs/hires/hires_forestflow.yaml"
SELECTION = ("numerical_backend", "sampler", "nuts", "out_folder")


@pytest.fixture(scope="module")
def jax():
    jax = pytest.importorskip("jax")
    pytest.importorskip("numpyro")
    jax.config.update("jax_enable_x64", True)
    return jax


def test_defaults_and_paired_yaml_change_no_scientific_setting():
    base = Args.from_yaml(BASE, verbose=False)
    assert (base.numerical_backend, base.sampler) == ("numpy", "emcee")
    assert base.nuts["num_chains"] == 4
    for name, (backend, sampler) in {"hires_forestflow_jax.yaml": ("jax", "emcee"),
                                     "hires_forestflow_jax_nuts.yaml": ("jax", "nuts")}.items():
        other = Args.from_yaml(f"configs/hires/{name}", verbose=False)
        assert (other.numerical_backend, other.sampler) == (backend, sampler)
        a, b = base.to_config(), other.to_config()
        changed = {key for key in set(a) | set(b) if a.get(key) != b.get(key)}
        assert changed <= set(SELECTION), changed
    with pytest.raises(ValueError, match="nuts needs numerical_backend: jax"):
        Analysis(Args.from_yaml(BASE, verbose=False, sampler="nuts"), create_output=False)


def test_jax_backend_minimizer_emcee_and_nuts_round_trip(jax, tmp_path):
    from cup1d.postprocessing.posterior.samples import PosteriorSamples

    args = Args.from_yaml(BASE, verbose=False, numerical_backend="jax", sampler="nuts",
                          minimizer={"lsq_max_nfev": 4, "check_nelder_mead": False},
                          nuts={"num_warmup": 10, "num_samples": 6, "num_chains": 2,
                                "chain_method": "sequential"})
    analysis = Analysis(args, out_folder=str(tmp_path))
    fitter = analysis.fitter
    assert fitter.numerical_backend == "jax" and fitter.compiled_residuals is not None
    start = fitter.sampling_point_from_parameters()
    assert np.isclose(fitter.get_chi2(start), 802.2335942886596, rtol=1e-12)

    # emcee with JAX: the compiled batch posterior equals the NumPy one,
    # rejected rows and blob placeholders included
    rng = np.random.default_rng(3)
    points = np.clip(start + rng.normal(scale=0.08, size=(12, len(start))), -0.05, 1.05)
    numpy_rows = fitter.log_prob_and_blobs_batch(points)
    jax_rows = fitter._jax_log_prob_and_blobs_batch(points)
    for row_np, row_jax in zip(numpy_rows, jax_rows):
        if row_np[0] == analysis.like.min_log_like:
            assert row_jax[0] == row_np[0]
        else:
            assert abs(row_jax[0] - row_np[0]) < 1e-5
        np.testing.assert_allclose(row_jax[1:], row_np[1:], rtol=1e-10, equal_nan=True)
    assert any(row[0] == analysis.like.min_log_like for row in numpy_rows)
    assert any(row[0] > analysis.like.min_log_like for row in numpy_rows)

    # minimizer with JAX Jacobians, saved and reloaded with the same backend
    analysis.run_minimizer(start, restart=True)
    assert fitter.lsq_result.njev > 0
    saved = Path(fitter.save_directory) / "minimizer_results.npy"
    payload = np.load(saved, allow_pickle=True).item()
    meta = payload["numerics"]
    assert meta["numerical_backend"] == "jax" and meta["dtype"] == "float64"
    assert meta["jax_enable_x64"] and "cpu" in meta["device"].lower()
    reloaded = Analysis.from_results(saved)
    assert reloaded.fitter.numerical_backend == "jax"
    assert np.isclose(reloaded.fitter.mle_chi2, fitter.mle_chi2, rtol=1e-10)

    # NUTS: chain/draw axes, ordinary log posterior, blinded blobs, metadata
    analysis.run_sampler()
    assert fitter.chain.shape == (6, 2, fitter.ndim)
    assert fitter.lnprob.shape == (6, 2) and fitter.blobs.shape == (6, 2, len(fitter.blob_names))
    np.testing.assert_allclose(fitter.lnprob[0, 0], fitter.log_prob(fitter.chain[0, 0]), atol=1e-5)
    diagnostics = fitter.sampler_diagnostics
    assert {"max_rhat", "min_ess_bulk", "min_ess_tail", "divergences", "gates"} <= set(diagnostics)
    sampler_file = Path(fitter.save_directory) / "sampler_results.npy"
    payload = np.load(sampler_file, allow_pickle=True).item()
    assert payload["sampler"] == "nuts" and payload["chain_axes"] == ["draw", "chain", "parameter"]
    assert payload["numerics"]["nuts_settings"]["num_chains"] == 2
    assert (payload["chain_burn_in"], payload["chain_thin"]) == (0, 1)
    restored = Analysis.from_results(sampler_file)
    assert restored.fitter.sampler_name == "nuts"
    np.testing.assert_array_equal(restored.fitter.chain, fitter.chain)
    assert set(restored.fitter.nuts_fields) >= {"diverging", "potential_energy", "tree_depth"}
    samples = PosteriorSamples.from_cup1d_folder(fitter.save_directory)
    assert len(samples.column("Delta2_star")) == 12

    # an older product (no numerics/sampler fields) loads as an emcee chain
    for key in ("numerics", "sampler", "chain_axes", "nuts_path"):
        payload.pop(key)
    old = Path(fitter.save_directory) / "old_sampler_results.npy"
    np.save(old, payload)
    legacy = Analysis.from_results(old)
    assert legacy.fitter.sampler_name == "emcee"
    np.testing.assert_array_equal(legacy.fitter.chain, fitter.chain)
