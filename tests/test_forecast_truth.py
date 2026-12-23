"""The lace_mpg forecast likelihood vanishes at its truth."""

from pathlib import Path

import pytest

from cup1d import Analysis, Args
from lace.configuration import get_data_path


CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/forecasts/DESIY1_QMLE3_mpgcen_lace_mpg.yaml"
)
# The truth has null metals at amplitude -20 (exactly zero contamination); the fit's
# null amplitudes are set to the truth ones here.
TRUTH_METALS = {"f_Lya_SiIII": -20.0, "f_Lya_SiII": -20.0, "f_SiIIa_SiIIb": -20.0}


@pytest.mark.external_model
def test_forecast_chi2_vanishes_at_truth():
    model_directory = get_data_path() / "GPmodels" / "CH24_mpgcen_gpr"
    if not model_directory.is_dir():
        pytest.skip(f"requires the external LaCE model bundle at {model_directory}")

    args = Args.from_yaml(CONFIG, verbose=False, fid_cont=TRUTH_METALS)
    # the overrides are merged into the YAML's fid_cont block, not replacing it
    for name, value in TRUTH_METALS.items():
        assert all(v == value for v in args.fid_cont[name])
    assert args.fid_cont["HCD_damp1_otype"] == "exp_soft"

    like = Analysis(args, create_output=False).like
    truth = {name: like.truth["like_params"][name] for name in like.free_param_names}
    assert like.get_chi2(parameters=truth) < 1e-6


def test_true_theory_keeps_the_truth_nodes():
    """A truth with more nodes than the fit keeps them in the true theory (it was cut to the fit's)."""
    from cup1d.likelihood.parameters import set_free_likelihood_parameters, true_free_parameters

    path = Path(__file__).resolve().parents[1] / "configs/forecasts/DESIY1_QMLE3_mpgcen_forest_mpg_gp_dr1cont.yaml"
    args = Args.from_yaml(path, verbose=False)
    args.true_cont["n_s_Lya_SiII"] = 2
    args.true_cont["s_Lya_SiII_znodes"] = [2.2, 4.2]
    free = set_free_likelihood_parameters(args, emulator_label=args.emulator_label)
    assert "s_Lya_SiII_0" in free and "s_Lya_SiII_1" not in free  # the fit has one node
    true = true_free_parameters(args, free)
    assert "s_Lya_SiII_0" in true and "s_Lya_SiII_1" in true
    assert [p for p in true if p.startswith(("As", "ns", "tau_eff"))] == \
        [p for p in free if p.startswith(("As", "ns", "tau_eff"))]


@pytest.mark.external_model
def test_forest_mpg7a_truth_keeps_the_filtering_history():
    """The forest_mpg7a truth has the filtering scale of its simulation at every redshift."""
    import numpy as np
    from cup1d.emulator.factory import set_emulator
    from cup1d.theory.factory import set_theory

    path = (Path(__file__).resolve().parents[1]
            / "configs/forecasts/DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg7a_base3.yaml")
    args = Args.from_yaml(path, verbose=False, synthetic=True)
    try:
        emulator = set_emulator(emulator_label=args.emulator_label, projection=args.projection)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    zs = np.arange(2.2, 4.21, 0.2)
    pressure = set_theory(args, emulator, [], fid_or_true="true", zs=zs).model_igm.models["P_model"]
    np.testing.assert_allclose(pressure.get_kF_kms(zs, name_par="kF_filt_kms"), pressure.fid_interp["kF_filt_kms"](zs))
