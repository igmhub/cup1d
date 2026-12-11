"""T10: the JAX likelihood on the DR1+hires mpg_central mock equals NumPy.

Mocks on the same measurements pass ``validate_jax_baseline``; only the data
vector differs. Compares the legacy log posterior, chi2, support and blobs of
the NumPy batch posterior and of the compiled JAX batch posterior at the
truth, the fiducial start and 30 scattered points (admitted and rejected).

    JAX_ENABLE_X64=1 python t10_mock_check.py OUT.json
"""

import json
import sys
import tempfile

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from cup1d import Analysis, Args  # noqa: E402

CONFIG = "configs/mocks/mpg_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp.yaml"


def main(path):
    analysis = Analysis(Args.from_yaml(CONFIG, verbose=False, numerical_backend="jax"),
                        out_folder=tempfile.mkdtemp(), create_output=False)
    fitter = analysis.fitter
    truth = {name: fitter.truth[name] for name in fitter.like.free_param_names}
    finite_truth = all(np.isfinite(list(truth.values())))
    start = fitter.sampling_point_from_parameters()
    points = [start]
    if finite_truth:
        points.append(np.clip([fitter.value_in_cube(name, truth[name])
                               for name in fitter.like.free_param_names], 0, 1))
    rng = np.random.default_rng(8)
    # null amplitudes (otype square at 0) sit on the cube edge: clip into the
    # cube, plus two points just outside the flat bounds
    for scale in (0.01, 0.03, 0.1):
        points += list(np.clip(start + rng.normal(scale=scale, size=(10, len(start))), 0.0, 1.0))
    points += list(np.clip(start + rng.normal(scale=0.03, size=(2, len(start))), -0.02, 1.02))
    points = np.array(points)
    numpy_rows = fitter.log_prob_and_blobs_batch(points)
    out = fitter.compiled_residuals.evaluate_batch(jnp.asarray(points))
    lp_jax = np.asarray(out["legacy_log_posterior"])
    lp_np = np.array([row[0] for row in numpy_rows])
    rejected_np = lp_np == analysis.like.min_log_like
    rejected_jax = lp_jax == analysis.like.min_log_like
    admitted = ~rejected_np
    blobs_np = np.array([row[1:] for row in numpy_rows])
    blobs_jax = np.stack([np.asarray(out["legacy_blob"][n]) for n in fitter.blob_names], 1)
    result = {
        "n_points": len(points), "n_admitted": int(admitted.sum()),
        "support_identical": bool(np.array_equal(rejected_np, rejected_jax)),
        "max_abs_delta_log_posterior": float(np.max(np.abs(lp_jax[admitted] - lp_np[admitted]))),
        "max_rel_delta_blob": float(np.nanmax(np.abs(blobs_jax[admitted] / blobs_np[admitted] - 1))),
        "chi2_start_numpy": float(fitter.get_chi2(start)),
        "chi2_start_jax": float(np.asarray(out["chi2"])[0]),
        "truth_chi2": getattr(fitter, "truth_chi2", None),
        "chi2_truth_point": None if not finite_truth else float(fitter.get_chi2(points[1])),
    }
    print(json.dumps(result, indent=1))
    json.dump(result, open(path, "w"), indent=1, default=float)
    assert result["support_identical"] and result["max_abs_delta_log_posterior"] < 1e-5


if __name__ == "__main__":
    main(sys.argv[1])
