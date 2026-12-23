"""Star values cannot be blinded or unblinded twice."""

import pickle

import numpy as np
import pytest

from cup1d.utils.blinding import Blinding, StarValues, apply_blinding, apply_unblinding

BLIND = Blinding({"Delta2_star": 0.05, "n_star": 0.01, "alpha_star": 0.0})
TRUE = {"Delta2_star": 0.35, "n_star": -2.30}


def test_round_trip():
    blinded = BLIND.blind(StarValues(TRUE, blinded=False))
    assert blinded.blinded and blinded["Delta2_star"] == pytest.approx(0.40)
    true = BLIND.unblind(blinded)
    assert not true.blinded and dict(true) == pytest.approx(TRUE)
    assert blinded["Delta2_star"] == pytest.approx(0.40)  # input untouched


@pytest.mark.parametrize("unblind", [BLIND.unblind, lambda values: apply_unblinding(BLIND, values)])
def test_unblinding_twice_raises(unblind):
    once = unblind({"Delta2_star": 0.40, "n_star": -2.29})  # a plain dict, taken as blinded
    for values in (once, once.copy(), pickle.loads(pickle.dumps(once))):
        with pytest.raises(ValueError, match="subtracted twice"):
            unblind(values)


def test_blinding_twice_raises():
    values = apply_blinding(BLIND, StarValues(TRUE, blinded=False))
    with pytest.raises(ValueError, match="added twice"):
        apply_blinding(BLIND, values)


def test_unblinding_never_modifies_the_input():
    """Re-running a notebook cell gives the same numbers."""
    samples = {"Delta2_star": np.full(3, 0.40), "n_star": np.full(3, -2.29)}
    blobs = np.zeros(3, dtype=[("Delta2_star", float), ("n_star", float)])
    first, second = (apply_unblinding(BLIND, samples) for _ in range(2))
    np.testing.assert_allclose(first["Delta2_star"], 0.35)
    np.testing.assert_array_equal(first["Delta2_star"], second["Delta2_star"])
    apply_unblinding(BLIND, blobs)
    assert (blobs["Delta2_star"] == 0).all()


def test_unblinded_runs_are_not_affected():
    """Zero offsets (mocks, forecasts): nothing to remove twice."""
    zero = Blinding({"Delta2_star": 0.0, "n_star": 0.0, "alpha_star": 0.0})
    assert dict(zero.unblind(zero.unblind(StarValues(TRUE, blinded=False)))) == TRUE
