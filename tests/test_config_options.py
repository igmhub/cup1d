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


def test_mock_labels_and_reference_edges(tmp_path):
    """Mocks of one simulation on several reference data sets (DR1 + hires)."""
    from types import SimpleNamespace

    from cup1d.p1ds.factory import is_synthetic_data_label, split_mock_label
    from cup1d.p1ds.synthetic.base_p1d_mock import reference_bin_edges

    assert split_mock_label("mpg_central") == ("mpg_central", None)
    assert split_mock_label("nyx_seed@Karacayli2022") == ("nyx_seed", "Karacayli2022")
    with pytest.raises(ValueError):
        split_mock_label("accel2@")
    assert is_synthetic_data_label("accel2@DESIY1_QMLE3")
    assert is_synthetic_data_label("forecast_Karacayli2022")
    assert not is_synthetic_data_label("Karacayli2022")

    # a mock keeps a subset of the reference centres and takes their (uneven) edges
    reference = SimpleNamespace(
        z=np.array([2.2, 2.4]),
        k_ikms=[np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 4.0, 8.0])],
        k_ikms_min=[np.array([0.5, 1.5, 3.0]), np.array([0.5, 1.5, 3.0, 6.0])],
        k_ikms_max=[np.array([1.5, 3.0, 6.0]), np.array([1.5, 3.0, 6.0, 12.0])],
    )
    lower, upper = reference_bin_edges(reference, [2.2, 2.4], [np.array([2.0, 4.0]), np.array([1.0, 8.0])])
    np.testing.assert_array_equal(lower[0], [1.5, 3.0])
    np.testing.assert_array_equal(upper[1], [1.5, 12.0])
    # a wavenumber that is not a reference centre: edges inferred as before
    assert reference_bin_edges(reference, [2.2], [np.array([2.5])]) == (None, None)

    # mock YAMLs select the synthetic defaults without synthetic=True
    path = tmp_path / "mock.yaml"
    path.write_text("data_label:\n  - mpg_central@DESIY1_QMLE3\n  - mpg_central@Karacayli2022\n")
    args = Args.from_yaml(path, verbose=False)
    assert args.synthetic and args.true_cosmo_label == "Planck18_wonu"
    assert not Args.from_yaml(path, verbose=False, synthetic=False).synthetic
    assert not Args.from_baseline().synthetic


def test_square_otype_hcd():
    """otype square: amplitude = coefficient^2, defaults are square roots."""
    from cup1d.utils.otypes import convert_otype

    np.testing.assert_allclose(convert_otype([0.0, 0.5], "square", "const"), [0.0, 0.25])
    np.testing.assert_allclose(convert_otype([0.25, -1.0], "const", "square"), [0.5, 0.0])
    np.testing.assert_allclose(convert_otype(np.log(0.25), "exp", "square"), 0.5)
    np.testing.assert_allclose(convert_otype(0.5, "square", "exp"), np.log(0.25))
    args = Args.from_baseline(fid_cont={f"HCD_damp{i}_otype": "square" for i in range(1, 5)})
    priors = args.fid_cont["flat_priors"]
    np.testing.assert_allclose(priors["HCD_damp1"][-1], [0.0, np.sqrt(0.97)])
    np.testing.assert_allclose(priors["HCD_damp2"][-1], [0.0, np.sqrt(0.37)])
    from cup1d.models.contaminants.model_contaminants import Contaminants
    from cup1d.likelihood.parameters import set_free_likelihood_parameters

    free = set_free_likelihood_parameters(args, emulator_label=args.emulator_label)
    cont = Contaminants(free_param_names=free, pars_cont=args.fid_cont)
    hcd = cont.hcd_model
    z = np.array([2.4, 3.0])
    values = {name: 0.5 for name in hcd.params if name.startswith("HCD_damp1")}
    np.testing.assert_allclose(hcd.get_value("HCD_damp1", z, like_params=values).ravel(), 0.25)
