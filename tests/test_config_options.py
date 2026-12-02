"""Options that move modelling and numerical choices from code to the YAML."""

import numpy as np
import pytest

from cup1d import Args


def test_tables_come_from_the_yaml():
    """Flat priors, fiducial and null values are configurable per family."""
    args = Args.from_baseline()
    assert args.fid_cont["flat_priors"]["f_Lya_SiIII"] == [[-1, 1], [-6, -2]]
    changed = Args.from_baseline(fid_cont={"flat_priors": {"f_Lya_SiIII": [[-1, 1], [-7, -2]]},
                                           "fiducial_values": {"s_Lya_SiIII": 5.5}})
    assert changed.fid_cont["flat_priors"]["f_Lya_SiIII"] == [[-1, 1], [-7, -2]]
    # other families keep their defaults
    assert changed.fid_cont["flat_priors"]["f_Lya_SiII"] == [[-1, 1], [-6, -2]]
    np.testing.assert_array_equal(changed.fid_cont["s_Lya_SiIII"], [5.5, 5.5])
    np.testing.assert_array_equal(args.fid_cont["s_Lya_SiIII"], [5.0, 5.0])
    # without free nodes, a family takes its null value
    assert args.fid_cont["HCD_const"][-1] == args.fid_cont["fixed_values"]["HCD_const"]
    assert args.fid_syst["flat_priors"]["R_coeff"] == [[-0.5, 0.5], [-0.1, 0.1]]


def test_config_fingerprint_tracks_every_setting():
    base = Args.from_baseline()
    assert base.config_fingerprint() == Args.from_baseline().config_fingerprint()
    assert base.config_fingerprint() != Args.from_baseline(hull_margin=0.06).config_fingerprint()
    assert base.config_fingerprint() != Args.from_baseline(projection={"n_low": 40}).config_fingerprint()


def test_retired_system_option_is_ignored():
    with pytest.warns(UserWarning, match="retired"):
        args = Args.from_baseline(system="nersc")
    assert not hasattr(args, "system")


def test_ineffective_options_are_reported():
    from cup1d.configuration.checks import ineffective_options

    assert ineffective_options(Args.from_baseline()) == []
    names = [name for name, _ in ineffective_options(
        Args.from_baseline(vary_alphas=True, path_data="/tmp", projection={"n_low": 40}))]
    assert names == ["path_data", "vary_alphas", "projection"]


def test_desi_scale_cuts():
    """kmin/kmax/Nyquist options of the DESI reader; null keeps the current cuts."""
    from cup1d.p1ds.factory import set_p1d

    base = set_p1d(Args.from_baseline(), "DESIY1_QMLE3")
    default = set_p1d(Args.from_baseline(kmax_nyquist_fraction=0.5, kmin_ikms=1e-3), "DESIY1_QMLE3")
    for k_base, k_default in zip(base.k_ikms, default.k_ikms):
        np.testing.assert_array_equal(k_base, k_default)
    cut = set_p1d(Args.from_baseline(kmax_ikms=0.02, kmin_ikms=0.002), "DESIY1_QMLE3")
    for k_base, k_cut in zip(base.k_ikms, cut.k_ikms):
        np.testing.assert_array_equal(k_cut, k_base[(k_base > 0.002) & (k_base < 0.02)])
    assert cut.full_cov_P1D_kms.shape[0] == sum(len(k) for k in cut.k_ikms)


def test_emulator_redshift_domain():
    from cup1d.emulator.factory import TRAINING_ZMIN, Emulator

    class Model:
        emu_params = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]
        z_max = 4.0

    emulator = Emulator("fixture", model=Model())
    assert (emulator.zmin, emulator.zmax) == (TRAINING_ZMIN, 4.0)
    emulator.check_redshifts([2.2, 4.0])
    with pytest.raises(ValueError, match="outside the domain"):
        emulator.check_redshifts([2.2, 4.2])


def test_igm_prior_options():
    """The IGM prior construction follows its YAML options."""
    from cup1d.models.igm.model_igm import IGM

    args = Args.from_baseline()
    names = ["tau_eff_0"]
    base = IGM(free_param_names=names, pars_igm=args.fid_igm).priors
    wider = dict(args.fid_igm, prior_margin=0.1, prior_slope_factor=3.0)
    priors = IGM(free_param_names=names, pars_igm=wider).priors
    for name in base:
        np.testing.assert_allclose(np.asarray(priors[name][0]), 1.5 * np.asarray(base[name][0]))
    np.testing.assert_allclose(np.asarray(priors["tau_eff"][1]), np.asarray(base["tau_eff"][1]) * 1.1 / 1.05)
