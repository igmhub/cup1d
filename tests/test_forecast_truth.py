"""The lace_mpg forecast likelihood vanishes at its truth."""

from pathlib import Path

import pytest

from cup1d import Analysis, Args
from lace.configuration import get_data_path


CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/forecasts/DESIY1_QMLE3_mpgcen_lace_mpg_hcdsq.yaml"
)
# The truth has null metals at amplitude -20 (exactly zero contamination);
# the YAML starts the fit's metal amplitudes at -10 (chi2 0.098 at the truth),
# so the fit's null amplitudes are set to the truth ones here.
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
    assert args.fid_cont["HCD_damp1_otype"] == "square"
    assert all(v == 2.1 for v in args.fid_cont["s_Lya_SiIII"])

    like = Analysis(args, create_output=False).like
    truth = {name: like.truth["like_params"][name] for name in like.free_param_names}
    assert like.get_chi2(parameters=truth) < 1e-6
