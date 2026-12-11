"""Freeze a read-only DR1+hires ForestFlow reference at the current checkout."""

from __future__ import annotations

import hashlib
import gzip
import json
import platform
import subprocess
import time
from unittest.mock import patch
from pathlib import Path

import numpy as np

from cup1d import Analysis, Args
from cup1d.likelihood.likelihood import emulator_covariance_path
from forestflow.emulator.loading import gp_emulator_path
from cup1d.p1ds.observations.data_DESIY1 import set_p1d_filename
from cup1d.p1ds.base_p1d_data import BaseDataP1D


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/hires/hires_forestflow.yaml"
EXPECTED_CHI2 = 802.2335942886596


def sha256(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def version(name):
    from importlib.metadata import PackageNotFoundError, version as get_version

    try:
        return get_version(name)
    except PackageNotFoundError:
        return None


def repo_revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def reference_point(analysis, name, cube):
    cube = np.asarray(cube, dtype=float)
    parameters = analysis.fitter.parameters_from_sampling_point(cube)
    t0 = time.perf_counter()
    log_like, _, blob = analysis.like.get_log_like(parameters, return_blob=True)
    chi2 = float(analysis.like.get_chi2(parameters))
    log_prior = float(analysis.like.get_log_prior(parameters))
    log_posterior = float(analysis.like.log_prob(parameters))
    stages = {}
    if np.isfinite(log_like):
        z_union = np.unique(np.concatenate([np.atleast_1d(data.z) for data in analysis.data.values()]))
        igm = analysis.theory.model_igm.models
        stages["z_union"] = z_union.tolist()
        stages["IGM_histories"] = {
            "mF": np.asarray(igm["F_model"].get_mean_flux(z_union, like_params=parameters)).tolist(),
            "sigT_kms": np.asarray(igm["T_model"].get_sigT_kms(z_union, like_params=parameters)).tolist(),
            "gamma": np.asarray(igm["T_model"].get_gamma(z_union, like_params=parameters)).tolist(),
            "kF_kms": np.asarray(igm["P_model"].get_kF_kms(z_union, like_params=parameters)).tolist(),
        }
        original_emulator = analysis.like._emulator_p1d_per_dataset
        original_fine = analysis.theory.get_p1d_kms
        original_dataset = analysis.like._dataset_fine_p1d
        original_p3d = analysis.emulator.model.model_Arinyo.P3D_Mpc_k_mu

        def capture_emulator(*args, **kwargs):
            result = original_emulator(*args, **kwargs)
            stages["projected_P1D_Mpc"] = {
                key: np.asarray(value[0]).tolist() for key, value in result.items()
            }
            return result

        def capture_fine(*args, **kwargs):
            result = original_fine(*args, **kwargs)
            stages["fine_observed_P1D_kms"] = [np.asarray(row).tolist() for row in result]
            return result

        def capture_dataset(keys, key, p1ds, like_params):
            result = original_dataset(keys, key, p1ds, like_params)
            stages.setdefault("dataset_fine_P1D_kms", {})[key] = [np.asarray(row).tolist() for row in result]
            return result

        def capture_p3d(*args, **kwargs):
            result = original_p3d(*args, **kwargs)
            if name == "initial_global_fit" and "P3D_Mpc_sample" not in stages:
                values = np.asarray(result)
                stages["P3D_Mpc_sample"] = {
                    "shape": list(values.shape),
                    "first_256": values.ravel()[:256].tolist(),
                }
            return result

        with patch.object(analysis.like, "_emulator_p1d_per_dataset", side_effect=capture_emulator), \
             patch.object(analysis.theory, "get_p1d_kms", side_effect=capture_fine), \
             patch.object(analysis.like, "_dataset_fine_p1d", side_effect=capture_dataset), \
             patch.object(analysis.emulator.model.model_Arinyo, "P3D_Mpc_k_mu", side_effect=capture_p3d):
            model = analysis.like.get_p1d_kms(parameters, return_emu_params=True)
    else:
        model = None
    prediction = None if model is None else {
        key: [np.asarray(row).tolist() for row in rows] for key, rows in model[0].items()
    }
    emulator_inputs = None if model is None else {
        key: {label: np.asarray(values).tolist() for label, values in extras[0].items()}
        for key, extras in model[1].items()
    }
    if emulator_inputs is not None:
        gp = analysis.emulator.model.emulator
        stages["GP_transformed_mean"] = {}
        for key, inputs in emulator_inputs.items():
            rows = [
                {label: float(np.asarray(inputs[label])[index]) for label in gp.input_labels}
                for index in range(len(inputs[gp.input_labels[0]]))
            ]
            stages["GP_transformed_mean"][key] = {
                label: np.asarray(values).tolist()
                for label, values in gp.predict_transformed(rows).items()
            }
        stages["Arinyo_parameters"] = {
            key: {label: np.asarray(values).tolist() for label, values in analysis.emulator.arinyo(inputs).items()}
            for key, inputs in emulator_inputs.items()
        }
    return {
        "name": name, "cube": cube.tolist(), "accepted": bool(np.isfinite(log_like)),
        "chi2": chi2 if np.isfinite(chi2) else None,
        "log_likelihood": float(log_like) if np.isfinite(log_like) else None,
        "log_prior": log_prior, "log_posterior": log_posterior,
        "blob": np.asarray(blob).tolist(), "emulator_inputs": emulator_inputs,
        "predicted_P1D_kms": prediction, "stages": stages,
        "seconds": time.perf_counter() - t0,
    }


# backend/sampler selection added by plan T9: not scientific settings, absent
# from the frozen manifest (written before they existed)
SELECTION_KEYS = ("numerical_backend", "sampler", "nuts")


def assert_close_tree(actual, expected, path="", rtol=1e-10, atol=1e-12):
    """Nested dicts/lists equal: numbers to ``rtol``/``atol``, everything else exactly."""
    if isinstance(expected, dict):
        assert set(actual) == set(expected), f"stage keys changed at {path}"
        for key in expected:
            assert_close_tree(actual[key], expected[key], f"{path}/{key}", rtol, atol)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), f"stage length changed at {path}"
        for a, e in zip(actual, expected):
            assert_close_tree(a, e, path, rtol, atol)
    elif isinstance(expected, float) and isinstance(actual, (int, float)):
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=f"stage {path} changed")
    else:
        assert actual == expected, f"stage {path} changed"


def verify_reference(actual, expected):
    """Check scientific outputs without refreshing a frozen reference."""
    actual = dict(actual, resolved_config={key: value for key, value in actual["resolved_config"].items()
                                           if key not in SELECTION_KEYS})
    for key in ("resolved_config", "parameter_names", "datasets"):
        assert actual[key] == expected[key], f"baseline {key} changed"
    # the covariance bytes must match exactly; its derived floats (eigenvalue, maxima) are LAPACK
    # results that differ in the last bits between machines (NERSC vs laptop: 4e-16 relative)
    cov, frozen_cov = actual["joint_covariance"], expected["joint_covariance"]
    for key in ("keys", "shape", "sha256_float64"):
        assert cov[key] == frozen_cov[key], f"baseline joint_covariance {key} changed"
    for key in ("cross_block_max_abs", "symmetry_max_abs", "minimum_eigenvalue"):
        np.testing.assert_allclose(cov[key], frozen_cov[key], rtol=1e-10, atol=1e-15,
                                   err_msg=f"baseline joint_covariance {key} changed")
    for key, asset in expected["assets"].items():
        assert actual["assets"][key]["sha256"] == asset["sha256"], key
    assert len(actual["reference_points"]) == len(expected["reference_points"])
    for point, frozen in zip(actual["reference_points"], expected["reference_points"]):
        assert point["name"] == frozen["name"]
        assert point["accepted"] == frozen["accepted"]
        for key in ("chi2", "log_likelihood", "log_prior", "log_posterior"):
            if frozen[key] is None:
                assert point[key] is None
            else:
                np.testing.assert_allclose(point[key], frozen[key], rtol=0, atol=1e-8)
        if frozen["accepted"]:
            for label in frozen["predicted_P1D_kms"]:
                for values, reference in zip(point["predicted_P1D_kms"][label], frozen["predicted_P1D_kms"][label]):
                    np.testing.assert_allclose(values, reference, rtol=1e-10, atol=1e-12)


def main(output, verify=False):
    args = Args.from_yaml(CONFIG, verbose=False)
    t0 = time.perf_counter()
    analysis = Analysis(args, out_folder="/tmp/cup1d_jax_t0", create_output=False)
    setup_seconds = time.perf_counter() - t0
    cube = analysis.fitter.sampling_point_from_parameters()
    parameters = analysis.fitter.parameters_from_sampling_point(cube)
    t0 = time.perf_counter()
    chi2 = float(analysis.like.get_chi2(parameters))
    np.testing.assert_allclose(chi2, EXPECTED_CHI2, rtol=0, atol=1e-8)
    eval_seconds = time.perf_counter() - t0
    log_posterior = float(analysis.like.log_prob(parameters))
    points = [reference_point(analysis, "initial_global_fit", cube)]
    rng = np.random.default_rng(20261211)
    for index in range(3):
        trial = np.clip(cube + rng.normal(0.0, 0.002, len(cube)), 1e-6, 1 - 1e-6)
        points.append(reference_point(analysis, f"interior_{index}", trial))
    for index in (0, 1, 36):
        trial = cube.copy()
        trial[index] = 1e-5
        points.append(reference_point(analysis, f"near_lower_{index}", trial))
    rejected = cube.copy()
    rejected[0] = -0.01
    points.append(reference_point(analysis, "outside_As_bound", rejected))
    with patch("camb.CAMBparams", side_effect=AssertionError("hot-path CAMB construction")), \
         patch("camb.get_results", side_effect=AssertionError("hot-path CAMB results")), \
         patch("camb.get_background", side_effect=AssertionError("hot-path CAMB background")):
        repeated_chi2 = [float(analysis.like.get_chi2(parameters)) for _ in range(2)]
    assert np.allclose(repeated_chi2, chi2, rtol=0, atol=1e-10)
    covariance = analysis.like.joint_cov_P1D_kms
    assert analysis.like.joint_keys == ["DESIY1_QMLE3", "Karacayli2022"]
    cross = covariance[:len(analysis.data[analysis.like.joint_keys[0]].full_P1D_kms),
                       len(analysis.data[analysis.like.joint_keys[0]].full_P1D_kms):]
    report = {
        "revisions": {name: repo_revision(ROOT.parent / name) for name in ("cup1d", "LaCE", "ForestFlow")},
        "versions": {name: version(name) for name in ("python", "numpy", "scipy", "jax", "numpyro", "cup1d", "lace", "forestflow")},
        "python": platform.python_version(),
        "assets": {"yaml": sha256(CONFIG), "forestflow_gp": sha256(gp_emulator_path("forest_mpg_gp")),
                   "emulator_covariance": sha256(emulator_covariance_path(analysis.emulator)),
                   "DESI_measurement": sha256(set_p1d_filename("DESIY1_QMLE3")),
                   "Karacayli_measurement": sha256(Path(BaseDataP1D.BASEDIR) / "Karacayli2022/final-conservative-p1d-karacayli_etal2021.txt"),
                   "Karacayli_covariance": sha256(Path(BaseDataP1D.BASEDIR) / "Karacayli2022/final-conservative-covariance-karacayli_etal2021.txt"),
                   "initial_conditions": sha256(ROOT / "data/ics/DESIY1_QMLE3_Karacayli2022_forest_mpg_gp_ic_global.npy")},
        "resolved_config": args.to_config(),
        "parameter_definitions": list(analysis.like.free_params.values()),
        "parameter_names": list(parameters),
        "initial_cube": np.asarray(cube).tolist(),
        "initial_chi2": chi2,
        "initial_log_posterior": log_posterior,
        "reference_points": points,
        "hot_path_camb_calls": 0,
        "joint_covariance": {"keys": analysis.like.joint_keys, "shape": list(covariance.shape),
                             "sha256_float64": hashlib.sha256(np.asarray(covariance, dtype="<f8").tobytes()).hexdigest(),
                             "cross_block_max_abs": float(np.max(np.abs(cross))),
                             "symmetry_max_abs": float(np.max(np.abs(covariance - covariance.T))),
                             "minimum_eigenvalue": float(np.linalg.eigvalsh(covariance)[0])},
        "datasets": {key: {"z": np.asarray(data.z).tolist(),
                            "n_k": [len(k) for k in data.k_ikms],
                            "full_size": len(data.full_P1D_kms)} for key, data in analysis.data.items()},
        "timings_seconds": {"setup": setup_seconds, "first_chi2": eval_seconds},
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage_payload = {point["name"]: point.pop("stages") for point in report["reference_points"]}
    stage_bytes = gzip.compress(json.dumps(stage_payload, separators=(",", ":")).encode(), mtime=0)
    report["stage_file"] = output.name + ".stages.json.gz"
    report["stage_file_sha256"] = hashlib.sha256(stage_bytes).hexdigest()
    if verify:
        verify_reference(report, json.loads(output.read_text()))
        # intermediate stages: values, not bytes (they differ in the last bits between machines, 2e-15)
        frozen_stages = json.loads(gzip.decompress((output.parent / report["stage_file"]).read_bytes()))
        assert_close_tree(stage_payload, frozen_stages)
        print("T0 scientific reference verified")
    else:
        output.write_text(json.dumps(report, indent=2, default=str) + "\n")
        (output.parent / report["stage_file"]).write_bytes(stage_bytes)
    print(json.dumps({key: report[key] for key in ("initial_chi2", "initial_log_posterior", "joint_covariance", "timings_seconds")}, indent=2))


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--verify"):
        raise SystemExit("usage: t0_reference.py REPORT.json [--verify]")
    main(sys.argv[1], verify=len(sys.argv) == 3)
