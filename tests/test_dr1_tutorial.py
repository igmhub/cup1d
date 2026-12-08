"""Regression test for the baseline DR1 tutorial analysis."""

import numpy as np
import pytest

from cup1d import Analysis, Args
from lace.configuration import get_data_path


# Reference after scaling the full emulator covariance by the smooth data P1D
# (PSMOOTH) instead of the measured P1D (655.2820094791965 -> 695.066433), and
# interpolating it linearly in redshift between emulator snapshots instead of
# taking the nearest one (-> 695.861141), and the converged defaults
# k_rebin_factor 32 and n_k_emu 64 instead of 8 and null (-> 695.930961),
# and scaling it by cup1d's own smooth P1D (cup1d.p1ds.smooth_p1d, spline fitted
# to the whole measurement) instead of the file's PSMOOTH (commits dd6dd1b and
# 508dfcd; -> 683.323912), then the Rogers HCD templates at their own pivot
# z = 2 (they were evaluated around z = 3), the exponential resolution
# correction instead of its first-order expansion, and CAMB without the CMB
# (as Cobaya's CAMB) (-> 685.268296), then the IC file
# (DESIY1_QMLE3_lace_mpg_ic_global.npy) replaced by the current baseline best
# fit, which moves the test point (commit a3938e3; -> 676.977107).
EXPECTED_CHI_SQUARED = np.float64(676.977107)


@pytest.mark.external_model
def test_dr1_baseline_chi_squared(tmp_path):
    """The DR1 baseline chi2 matches the reference, and a saved minimizer
    result rebuilds the same configuration and chi2 with Analysis.from_results."""

    model_directory = get_data_path() / "GPmodels" / "CH24_mpgcen_gpr"
    if not model_directory.is_dir():
        pytest.skip(
            "DR1 baseline regression requires the external LaCE model bundle at "
            f"{model_directory}"
        )

    # (a) the likelihood itself at the IC point, which is outside the training
    # hull (the minimizer starts at the closest accepted point instead)
    arguments = Args.from_baseline(verbose=False, hull_reject=False)
    analysis = Analysis(arguments, out_folder=str(tmp_path))
    initial_point = analysis.fitter.sampling_point_from_parameters().copy()
    physical = analysis.fitter.parameters_from_sampling_point(initial_point)

    chi_squared = analysis.fitter.get_chi2(initial_point)
    np.testing.assert_allclose(analysis.like.get_chi2(physical), chi_squared)
    np.testing.assert_allclose(chi_squared, EXPECTED_CHI_SQUARED, rtol=1.0e-6)

    # (b) minimizer-results round trip: the file stores the frozen
    # configuration, from which from_results rebuilds the same analysis.
    analysis.fitter.set_mle(initial_point, chi_squared, force=True)
    minimizer_path = analysis.fitter.save_minimizer_results()
    minimizer_payload = np.load(minimizer_path, allow_pickle=True).item()
    assert minimizer_path.name == "minimizer_results.npy"
    assert minimizer_payload["config"] == arguments.to_config()

    restored = Analysis.from_results(minimizer_path)
    assert restored.args.to_config() == arguments.to_config()
    np.testing.assert_allclose(restored.fitter.mle_cube, initial_point)
    np.testing.assert_allclose(restored.fitter.mle_chi2, chi_squared)
    np.testing.assert_allclose(
        restored.fitter.get_chi2(initial_point), chi_squared, rtol=1.0e-12
    )
