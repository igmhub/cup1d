"""The emulator covariance is the sum of the terms listed in emu_cov_terms."""

from types import SimpleNamespace

import numpy as np
import pytest

from cup1d.likelihood.likelihood import emulator_covariance_path, emulator_error_covariance


def test_sum_of_terms():
    path = emulator_covariance_path(SimpleNamespace(emulator_label="forest_mpg7a", forestflow=True))
    names = ["emulator", "arinyo_scatter", "arinyo_bias", "cosmic_variance"]
    try:
        total = emulator_error_covariance(path, names)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    np.testing.assert_allclose(total["cov_zk"], sum(total["terms"].values()))
    # the emulator term alone is the leave-one-out covariance used until now
    l1o = np.load(path, allow_pickle=True).item()
    np.testing.assert_allclose(emulator_error_covariance(path, ["emulator"])["cov_zk"], l1o["cov_zk"], rtol=1e-6,
                               atol=1e-12)
    np.testing.assert_allclose(total["zz_zk"], l1o["zz_zk"])
    np.testing.assert_allclose(total["k_iMpc_zk"], l1o["k_iMpc_zk"])
