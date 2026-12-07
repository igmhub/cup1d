"""Analytic marginalization of the linear HCD amplitudes (YAML analytic_marg)."""

import numpy as np
import pytest

from cup1d import Analysis, Args
from lace.configuration import get_data_path

LINEAR_HCD = {f"HCD_damp{i}_otype": "const" for i in range(1, 5)}
WIDTHS = {"HCD_damp1": 0.97, "HCD_damp2": 0.37, "HCD_damp3": 0.37, "HCD_damp4": 0.37}


def _likelihood(tmp_path, name, **options):
    arguments = Args.from_baseline(verbose=False, hull_reject=False, file_ic=None, **options)
    return Analysis(arguments, out_folder=str(tmp_path / name)).like


@pytest.mark.external_model
def test_marginal_likelihood_is_exact(tmp_path):
    """Marginal likelihood, best fit and predictions match the sampled linear model."""
    if not (get_data_path() / "GPmodels" / "CH24_mpgcen_gpr").is_dir():
        pytest.skip("requires the external LaCE model bundle CH24_mpgcen_gpr")

    lin = _likelihood(tmp_path, "linear", fid_cont=LINEAR_HCD)
    marg = _likelihood(tmp_path, "marg", fid_cont=LINEAR_HCD, analytic_marg=WIDTHS)
    names = marg.marg_names
    assert len(names) == 8 and set(names) <= set(lin.free_params)
    assert not set(names) & set(marg.free_params)
    assert len(marg.free_params) == len(lin.free_params) - 8

    point = {name: p["value"] for name, p in marg.free_params.items()}
    cond = marg.marginalized_coefficients(point)
    a_hat, F = cond["mean"], cond["F"]
    S_inv = np.diag(1.0 / marg.marg_sigma**2)

    def penalized(a):
        return lin.get_chi2(point | dict(zip(names, a))) + a @ S_inv @ a

    ref = penalized(a_hat)
    rng = np.random.default_rng(1)
    for _ in range(2):
        a = rng.multivariate_normal(a_hat, cond["cov"])
        assert penalized(a) - ref == pytest.approx((a - a_hat) @ F @ (a - a_hat), abs=1e-6)

    _, logdet = np.linalg.slogdet(F)
    log_marg = marg.get_log_like(point, ignore_log_det_cov=True)[0]
    assert -2 * log_marg == pytest.approx(ref + logdet, abs=1e-6)
    # chi2 reported with marginalization: that of the conditional best fit
    assert marg.get_chi2(point) == pytest.approx(lin.get_chi2(point | dict(zip(names, a_hat))))


@pytest.mark.external_model
def test_nonlinear_family_is_rejected(tmp_path):
    """Log (otype exp) amplitudes cannot be marginalized analytically."""
    if not (get_data_path() / "GPmodels" / "CH24_mpgcen_gpr").is_dir():
        pytest.skip("requires the external LaCE model bundle CH24_mpgcen_gpr")
    with pytest.raises(ValueError, match="otype"):
        _likelihood(tmp_path, "exp", analytic_marg={"HCD_damp1": 0.97})
