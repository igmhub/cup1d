"""The configuration registry, the defaults files and the code agree (cup1d.configuration.registry)."""

import glob
import os

import pytest

from cup1d.configuration import cm2026
from cup1d.configuration.args import Args, run_kind
from cup1d.configuration.registry import check_registry
from cup1d.utils.utils import get_path_repo

REPO = get_path_repo("cup1d")


def test_registry_agrees_with_defaults_and_code():
    assert check_registry() == []


def test_layers_only_add_options():
    data = cm2026.make_cm2026_defaults("data")
    forecast = cm2026.make_cm2026_defaults("forecast")
    mock = cm2026.make_cm2026_defaults("mock")
    assert set(data) < set(forecast) < set(mock)
    for name in data:  # the layers never change a general option
        assert repr(forecast[name]) == repr(data[name]) == repr(mock[name])
    assert "true_cosmo_label" in forecast and "apply_smoothing" not in forecast


def test_run_kind_from_labels():
    assert run_kind(False, ["DESIY1_QMLE3"]) == "data"
    assert run_kind(True, ["forecast_DESIY1_QMLE3", "forecast_Karacayli2022"]) == "forecast"
    assert run_kind(True, ["nyx_central@DESIY1_QMLE3"]) == "mock"
    assert run_kind("forecast") == "forecast"


def test_unknown_nested_option_raises():
    with pytest.raises(ValueError, match="Unknown option mcmc.n_walker"):
        Args(mcmc={"n_walker": 10})


def test_every_config_loads():
    files = [f for f in glob.glob(os.path.join(REPO, "configs", "**", "*.yaml"), recursive=True)
             if os.sep + "cm2026" + os.sep not in f]
    assert files
    for filename in files:
        Args.from_yaml(filename, verbose=False)
