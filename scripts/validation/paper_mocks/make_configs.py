"""DR1-only mocks with the DR1 paper baseline (2026-12-10): lace_mpg vs forest_mpg_gp.

The DR1 paper recovered the truth on mpg_central, mpg_seed, nyx_central (and sherwood) with lace_mpg.
These configs repeat that setup (synthetic defaults = paper baseline: log/exp contaminant amplitudes with
null -10, no kmax_ikms, no hull extension, IC correction on for Nyx, no cosmic-variance covariance), on
DESI DR1 QMLE3 only, for both emulators. Truth, IGM labels and nyx_seed snapshot fix are copied from
configs/mocks/<sim>/DESIY1_QMLE3_forest_mpg_gp.yaml.
Writes configs/mocks/<sim>/DESIY1_QMLE3_<emu>_paper.yaml.
"""
import yaml
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SIMS = ["mpg_central", "mpg_seed", "nyx_central", "nyx_seed"]
EMUS = ["lace_mpg", "forest_mpg_gp"]
NULL = {"f_Lya_SiIII": -10.0, "s_Lya_SiIII": 2.1, "f_Lya_SiII": -10.0, "s_Lya_SiII": 2.1,
        "f_SiIIa_SiIIb": -10.0, "s_SiIIa_SiIIb": 0.1, "f_SiIIa_SiIII": 0.0, "f_SiIIb_SiIII": 0.0,
        "HCD_damp1": -10.0, "HCD_damp2": -10.0, "HCD_damp3": -10.0, "HCD_damp4": -10.0, "HCD_const": 0.0}
KEEP = ("data_label", "syst_data_labels", "true_cosmo_label", "true_igm", "apply_smoothing", "mock_replace_z")

for sim in SIMS:
    src = yaml.safe_load(open(REPO / f"configs/mocks/{sim}/DESIY1_QMLE3_forest_mpg_gp.yaml"))
    for emu in EMUS:
        cfg = {k: src[k] for k in KEEP if k in src}
        cfg.update(emulator_label=emu, file_ic=None, fid_cont=dict(NULL),
                   out_folder=f"./mock_{sim}_paper/DESIY1_QMLE3/global_opt/{emu}")
        out = REPO / f"configs/mocks/{sim}/DESIY1_QMLE3_{emu}_paper.yaml"
        with open(out, "w") as f:
            f.write("# DR1 paper baseline on a DR1-only simulation mock (scripts/validation/paper_mocks/make_configs.py)\n")
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(out.relative_to(REPO))

# Current setup (configs/mocks/<sim>/DESIY1_QMLE3_forest_mpg_gp.yaml: square contaminant amplitudes,
# kmax_ikms 0.07, hull extension) with lace_mpg as well: DESIY1_QMLE3_lace_mpg_current.yaml.
for sim in SIMS:
    text = open(REPO / f"configs/mocks/{sim}/DESIY1_QMLE3_forest_mpg_gp.yaml").read()
    assert text.count("emulator_label: forest_mpg_gp") == 1
    text = text.replace("emulator_label: forest_mpg_gp", "emulator_label: lace_mpg")
    text = text.replace("global_opt/forest_mpg_gp", "global_opt/lace_mpg")
    out = REPO / f"configs/mocks/{sim}/DESIY1_QMLE3_lace_mpg_current.yaml"
    out.write_text("# lace_mpg copy of DESIY1_QMLE3_forest_mpg_gp.yaml (scripts/validation/paper_mocks/make_configs.py)\n" + text)
    print(out.relative_to(REPO))
