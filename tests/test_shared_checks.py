"""Checks shared by native cup1d and the Cobaya route, and the options of the CM2026 YAML."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from cup1d import Args


class _FakeLace:
    """LaCE-like emulator with a k range."""
    emulator_label = "fake"
    emu_params = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]
    kp_Mpc = 0.7
    kmin_Mpc = 0.02
    kmax_Mpc = 4.25


def test_emulator_k_range_raises_above_and_warns_below():
    from cup1d.emulator.factory import Emulator, check_emulator_k_range
    import cup1d.utils.warn_once as warn_once_module

    emulator = Emulator("fake", model=_FakeLace())
    assert (emulator.kmin_iMpc, emulator.kmax_iMpc) == (0.02, 4.25)
    inside = [("data", 3.0, np.linspace(0.001, 0.04, 10))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_emulator_k_range(emulator, inside, lambda z: 100.0)  # 0.1-4 /Mpc
    # data above kmax: stop
    with pytest.raises(ValueError, match="data reach above"):
        check_emulator_k_range(emulator, [("data", 3.0, np.array([0.001, 0.043]))], lambda z: 100.0)
    # data inside, only the evaluation grid around the last bin above: warn once
    warn_once_module._SEEN.discard(("emulator-above-kmax-grid", "fake"))
    with pytest.warns(UserWarning, match="extrapolates a little"):
        check_emulator_k_range(
            emulator, [("data", 3.0, np.array([0.001, 0.043]), np.array([0.001, 0.041]))],
            lambda z: 100.0)
    # below kmin: warned once (rank 0), the emulator extrapolates
    warn_once_module._SEEN.discard(("emulator-below-kmin", "fake"))
    with pytest.warns(UserWarning, match="extrapolates"):
        check_emulator_k_range(emulator, [("data", 3.0, np.array([1e-4, 0.01]))], lambda z: 100.0)


def test_admissible_inputs_and_p1d():
    from cup1d.theory.emulator_inputs import admissible_inputs
    from cup1d.theory.projection import admissible_p1d

    good = {"Delta2_p": np.array([0.3, 0.4]), "n_p": np.array([-2.3, -2.3]), "mF": np.array([0.8, 0.6]),
            "gamma": np.array([1.5, 1.4]), "sigT_Mpc": np.array([0.1, 0.1]), "kF_Mpc": np.array([10., 11.]),
            "mF_fid": np.array([2.0, 2.0])}  # ignored
    assert admissible_inputs(good) is True
    for name, value in (("mF", 1.0), ("gamma", -0.1), ("kF_Mpc", np.nan), ("Delta2_p", 0.0)):
        bad = dict(good, **{name: np.array([good[name][0], value])})
        assert admissible_inputs(bad) is False
    batch = {name: np.stack([values, values]) for name, values in good.items()}
    batch["mF"][1, 0] = 1.2
    np.testing.assert_array_equal(admissible_inputs(batch), [True, False])
    np.testing.assert_array_equal(admissible_p1d([[1.0, 2.0], [1.0, np.inf], [1.0, -1.0]]),
                                  [True, False, False])


def test_training_domain_counts_and_policy():
    from cup1d.emulator.hull import TrainingDomain

    rng = np.random.default_rng(1)
    points = rng.uniform(0.0, 1.0, size=(200, 6))
    names = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]
    inside = {name: np.full(2, 0.5) for name in names}
    outside = dict(inside, gamma=np.array([0.5, 1.5]))
    domain = TrainingDomain("mpg", [2.2, 2.4], margin=0.05, reject=True, points=points)
    assert domain.admit(inside) and not domain.admit(outside)
    assert (domain.checks, domain.outside) == (2, 1)
    assert domain.violations(outside, zs=[2.2, 2.4])[0][2] == [2.4]
    domain.reject = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert domain.admit(outside)  # kept, and counted
    assert (domain.checks, domain.outside, domain.outside_fraction) == (3, 2, 2 / 3)


def test_training_domain_extension():
    from cup1d.emulator.hull import TrainingDomain, extend_points

    rng = np.random.default_rng(2)
    points = rng.uniform(0.5, 1.0, size=(200, 6))
    names = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]
    extended = extend_points(points, names, {"n_p": 0.3, "Delta2_p": 0.2})
    assert extended.shape == (9 * 200, 6)
    np.testing.assert_array_equal(extended[4 * 200:5 * 200], points)  # (0, 0) shifts
    inside = {name: np.full(2, 0.75) for name in names}
    low_np = dict(inside, n_p=np.full(2, 0.75 - 0.5))
    high_d2 = dict(inside, Delta2_p=np.full(2, 1.15))
    plain = TrainingDomain("mpg", [2.2, 2.4], margin=0.05, points=points)
    wide = TrainingDomain("mpg", [2.2, 2.4], margin=0.05, points=points,
                          extend={"n_p": 0.3, "Delta2_p": 0.2})
    assert plain.admit(inside) and wide.admit(inside)
    assert not plain.admit(low_np) and wide.admit(low_np)
    assert not plain.admit(high_d2) and wide.admit(high_d2)
    with pytest.raises(ValueError):
        extend_points(points, names, {"alpha_p": 0.1})


def test_pivot_redshifts_are_configurable():
    from cup1d.likelihood.parameters import set_free_likelihood_parameters
    from cup1d.models.contaminants.model_contaminants import Contaminants
    from cup1d.models.contaminants.model_systematics import Systematics

    args = Args.from_baseline(fid_cont={"metal_z_0": 2.7, "hcd_z_0": 2.8}, fid_syst={"z_0": 2.9},
                              fid_igm={"z_0": 2.6})
    assert args.fid_igm["z_0"] == 2.6
    free = set_free_likelihood_parameters(args, emulator_label=args.emulator_label)
    cont = Contaminants(free_param_names=free, pars_cont=args.fid_cont)
    assert {model.z_0 for model in cont.metal_models.values()} == {2.7}
    assert cont.hcd_model.z_0 == 2.8
    syst = Systematics(free_param_names=free, pars_syst=args.fid_syst)
    assert syst.resolution_model.z_0 == 2.9
    # defaults
    base = Args.from_baseline()
    assert (base.fid_igm["z_0"], base.fid_cont["metal_z_0"], base.fid_syst["z_0"]) == (3.0, 3.0, 3.0)


def test_numerics_and_reader_cuts_come_from_the_yaml():
    from cup1d.inference.minimize import inference_setting
    from cup1d.p1ds.factory import resolved_scale_cuts
    from cup1d.p1ds.smooth_p1d import METHOD, method_label

    args = Args.from_baseline(minimizer={"neval": 50}, mcmc={"init_scale": 0.2}, min_log_like=-1e90)
    assert inference_setting(args, "minimizer", "neval") == 50
    assert inference_setting(args, "minimizer", "chi2_tol") == 0.1
    assert inference_setting(args, "mcmc", "init_scale") == 0.2
    assert args.min_log_like == -1e90
    base = Args.from_baseline()
    assert resolved_scale_cuts(base, "DESIY1_QMLE3") == {
        "kmin_ikms": 0.001, "kmax_ikms": None, "kmax_nyquist_fraction": 0.5, "max_cov": 1000.0}
    assert resolved_scale_cuts(Args.from_baseline(kmax_ikms=0.05), "Karacayli2022")["kmax_ikms"] == 0.05
    assert resolved_scale_cuts(base, "Chabanier2019") == {}
    # default smoothing settings keep the label (and the cache) of the existing smooth P1D
    assert method_label(base.smooth_p1d) == METHOD
    assert method_label({"lam_factor": 0.5}) != METHOD


def test_cosmo_priors_of_fixed_parameters_are_reported():
    from cup1d.configuration.checks import ineffective_options

    args = Args.from_baseline(cosmo_priors={"H0": [60.0, 80.0]})
    reasons = dict(ineffective_options(args))
    assert "not a free parameter" in reasons["cosmo_priors.H0"]
    assert "cosmo_priors.ombh2" not in reasons


def test_cosmology_domain_rule():
    from cup1d.theory.theory import cosmology_domain

    cosmo = SimpleNamespace(
        get_background_params=lambda: dict(H0=67.0, ombh2=0.022, omch2=0.12, mnu=0.0, nnu=3.044, omk=0.0),
        get_primordial_params=lambda: dict(nrun=0.0), get_H0=lambda: 67.0)
    domain = cosmology_domain(cosmo, {"H0": [50.0, 100.0], "mnu": [0.0, 1.0]}, ["As", "ns", "mnu"],
                              admitted={"H0": [68.0, 70.0]})
    assert domain["mnu"] == [0.0, 1.0]          # free: its prior
    assert domain["ombh2"] == [0.022, 0.022]    # fixed: its value
    assert domain["H0"] == [67.0, 70.0]         # admitted range, widened to the fiducial
    with pytest.raises(ValueError, match="no cosmo_priors"):
        cosmology_domain(cosmo, {}, ["omch2"])
