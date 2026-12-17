"""Synthetic data: P1D scaling the emulator covariance (emu_cov_p1d), covariance scaled to the signal, noise."""

import numpy as np
import pytest

from cup1d import Analysis, Args

pytestmark = pytest.mark.external_model

FORECAST = "configs/forecasts/DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_sq_dr1cont.yaml"


def _data(tmp_path, mode="lya", noise=False, scaling="signal"):
    args = Args.from_yaml(FORECAST, verbose=False)
    args.emu_cov_p1d, args.add_noise, args.mock_cov_scaling = mode, noise, scaling
    args.seed_noise, args.numerical_backend = 1, "numpy"
    return Analysis(args, out_folder=str(tmp_path), create_output=False).fitter.like.data


def test_lya_scale_and_signal_covariance(tmp_path):
    scaled, plain = _data(tmp_path), _data(tmp_path, scaling="none")
    for key, data in scaled.items():
        ratio = np.concatenate(data.P1Dsmooth_kms) / np.concatenate(data.P1D_kms)
        # contaminants (HCD at low k, SiIII oscillations) raise the observed P1D
        assert ratio.min() < 0.95 and np.all(np.isfinite(ratio))
        # covariance follows the signal: the mpg_central truth is above DR1 at high z
        r = np.sqrt(np.diag(data.full_cov_P1D_kms) / np.diag(plain[key].full_cov_P1D_kms))
        assert np.all(np.isfinite(r)) and r[data.full_zs > 3.9].mean() > 1.1
        assert np.allclose(data.full_cov_P1D_kms, data.full_cov_P1D_kms.T)


def test_spline_on_uncut_grid_keeps_the_data(tmp_path):
    lya, spline = _data(tmp_path, "lya", True), _data(tmp_path, "spline", True)
    for key, data in spline.items():
        # same kept realization in both modes, in the full vector and per redshift
        assert np.array_equal(data.full_P1D_kms, lya[key].full_P1D_kms)
        assert np.array_equal(np.concatenate(data.P1D_kms), data.full_P1D_kms)
        smooth = np.concatenate(data.P1Dsmooth_kms)
        assert np.all(np.isfinite(smooth)) and not np.allclose(smooth, data.full_P1D_kms)
