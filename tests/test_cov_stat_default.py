"""A P1D reader that gives no statistical covariance gets its full one."""

import numpy as np

from cup1d.p1ds.base_p1d_data import BaseDataP1D


def test_cov_stat_defaults_to_full_covariance():
    z = [2.2, 2.4]
    k = np.linspace(0.001, 0.02, 10)
    P1D = [np.full(10, 0.1), np.full(10, 0.2)]
    cov = [np.eye(10) * 1e-4, np.eye(10) * 2e-4]
    full_cov = np.eye(20) * 1e-4

    data = BaseDataP1D(
        z,
        [k, k],
        P1D,
        cov,
        full_zs=np.repeat(z, 10),
        full_P1D_kms=np.concatenate(P1D),
        full_cov_kms=full_cov,
    )

    assert len(data.cov_stat_P1D_kms) == 2
    for stat, total in zip(data.cov_stat_P1D_kms, cov):
        np.testing.assert_array_equal(stat, total)
    np.testing.assert_array_equal(data.full_cov_stat_P1D_kms, full_cov)
