"""Write the DR1 + hires (ForestFlow) variation files.

Each file in ``configs/hires/variations/`` holds ``base_config:
../hires_forestflow.yaml`` (the DR1 + hires baseline, read first by
``Args.from_yaml``) and only what the variation changes, as the DR1 set in
``configs/cm2026/variations/`` does on top of the CM2026 defaults. The DR1
variations are carried over with the data label of DESI adapted to the joint
data; the hires-specific ones follow (roadmap step 4).

    python scripts/configs/generate_hires_variations.py
"""
from pathlib import Path

import yaml

from cup1d.utils.utils import get_path_repo

OUT_DIR = Path(get_path_repo("cup1d")) / "configs" / "hires" / "variations"
HIRES = "Karacayli2022"
EMU = "forest_mpg_gp"


def fixed(*families):
    """Families not fitted: fixed at their null value (0 for square amplitudes)."""
    out = {}
    for name in families:
        out.update({f"n_{name}": 0, f"{name}_ztype": "pivot", f"{name}_fixed": True})
    return out


NO_RESOLUTION = {"n_R_coeff": 0, "R_coeff_ztype": "pivot", "R_coeff_fixed": True}
METALS_SQUARE = ("f_Lya_SiIII", "f_Lya_SiII", "f_SiIIa_SiIIb")
HCD = ("HCD_damp1", "HCD_damp2", "HCD_damp3", "HCD_damp4")

# name -> (comment, overrides). The DESI data label of the data variations
# replaces DESIY1_QMLE3 in data_label and in syst_data_labels.
METALS_ALL = ("f_Lya_SiIII", "s_Lya_SiIII", "f_Lya_SiII", "s_Lya_SiII", "f_SiIIa_SiIIb", "s_SiIIa_SiIIb",
              "f_SiIIa_SiIII", "f_SiIIb_SiIII")
SOFT = {**{f"{name}_otype": "exp" for name in METALS_SQUARE}, **{f"{name}_otype": "exp_soft" for name in HCD}}

VARIATIONS = {
    # data
    "DESIY1_QMLE": ("DESI DR1 P1D DESIY1_QMLE instead of DESIY1_QMLE3.",
                    {"data_label": ["DESIY1_QMLE", HIRES], "syst_data_labels": ["DESIY1_QMLE"]}),
    "DESIY1_FFT3_dir": ("DESI DR1 P1D DESIY1_FFT3_dir instead of DESIY1_QMLE3.",
                        {"data_label": ["DESIY1_FFT3_dir", HIRES], "syst_data_labels": ["DESIY1_FFT3_dir"]}),
    "zmin": ("Redshifts z >= 2.6 only.", {"z_min": 2.6, "fid_syst": {"n_R_coeff": 9}}),
    "zmax": ("Redshifts z <= 3.4 only.", {"z_max": 3.4, "fid_syst": {"n_R_coeff": 6}}),
    "data_syst_diag": ("Diagonal DESI systematic covariance (DESI reader only).",
                       {"cov_syst_type": "red_diag"}),
    "bias_eBOSS": ("DESI P1D multiplied by 0.95 (DESI reader only).", {"data_bias": 0.95}),
    # emulator and covariance
    "no_emu_cov": ("No emulator covariance.", {"cov_factor": {"val_emu": 0.0}}),
    "emu_diag": ("Diagonal emulator covariance.", {"emu_cov_type": "diagonal"}),
    "emu_block": ("Block-diagonal emulator covariance.", {"emu_cov_type": "block"}),
    "infl_emu_cov": ("Emulator covariance x 1.25.", {"cov_factor": {"val_emu": 1.25}}),
    "no_inflate": ("Statistical covariance not inflated.", {"cov_factor": {"val_stat": 1.0}}),
    "emu_lace_mpg": ("LaCE GP emulator on the MPG suite instead of ForestFlow.",
                     {"emulator_label": "lace_mpg"}),
    "nyx": ("LaCE emulator on the Nyx suite, with the Nyx fiducial IGM (ForestFlow has no Nyx "
            "version).",
            {"emulator_label": "lace_nyx", "file_ic": "DESIY1_QMLE3_lace_nyx_ic_global.npy",
             "fid_igm": {"label_mF": "nyx_central", "label_T": "nyx_central", "label_kF": "nyx_central"}}),
    # cosmology
    "cosmo": ("Fiducial cosmology DESIDR2_ACT.", {"fid_cosmo_label": "DESIDR2_ACT"}),
    "cosmo_74": ("Fiducial cosmology Planck18_h74.", {"fid_cosmo_label": "Planck18_h74"}),
    "cosmo_mnu_varh": ("Fiducial cosmology Planck18_mnu03_varh.",
                       {"fid_cosmo_label": "Planck18_mnu03_varh"}),
    "cosmo_low_3sig": ("Fiducial cosmology Planck18_low3s_omh2.",
                       {"fid_cosmo_label": "Planck18_low3s_omh2"}),
    "cosmo_high_3sig": ("Fiducial cosmology Planck18_high3s_omh2.",
                        {"fid_cosmo_label": "Planck18_high3s_omh2"}),
    # IGM
    "more_igm": ("6 redshift nodes per IGM parameter instead of 4.",
                 {"fid_igm": {"n_tau_eff": 6, "n_sigT_kms": 6, "n_gamma": 6, "n_kF_kms": 6}}),
    "IGM_priors": ("fid_igm.priors = 1.1, as the DR1 IGM_priors variation.", {"fid_igm": {"priors": 1.1}}),
    # contaminants
    "HCD0": ("HCD_const free (one node).",
             {"fid_cont": {"n_HCD_const": 1, "HCD_const_fixed": False}}),
    "HCD_BOSS": ("BOSS HCD model (hcd_model_type BOSS); HCD_damp2-4 fixed at 0.",
                 {"fid_cont": {"hcd_model_type": "BOSS", **fixed("HCD_damp2", "HCD_damp3", "HCD_damp4")}}),
    "HCD_linear": ("HCD amplitudes linear (A flat, A >= 0) instead of square.",
                   {"fid_cont": {f"{name}_otype": "const" for name in HCD}}),
    "DLAs": ("Only the DLA terms: LLS and sub-DLA terms fixed at 0.",
             {"fid_cont": fixed("HCD_damp1", "HCD_damp2")}),
    "LLS_nz4": ("4 redshift nodes for the LLS term.", {"fid_cont": {"n_HCD_damp1": 4}}),
    "metal_thin": ("f_SiIIa_SiIII and f_SiIIb_SiIII fixed.",
                   {"fid_cont": fixed("f_SiIIa_SiIII", "f_SiIIb_SiIII")}),
    "metal_deco": ("s_Lya_SiIII and s_Lya_SiII fixed.", {"fid_cont": fixed("s_Lya_SiIII", "s_Lya_SiII")}),
    "metal_si2": ("f_SiIIa_SiIIb fixed at 0 and s_SiIIa_SiIIb fixed.", {"fid_cont": fixed("f_SiIIa_SiIIb", "s_SiIIa_SiIIb")}),
    "metal_trad": ("Only the Lya-SiIII and Lya-SiII amplitudes free (other metal families fixed).",
                   {"fid_cont": fixed("s_Lya_SiIII", "s_Lya_SiII", "f_SiIIa_SiIIb", "s_SiIIa_SiIIb",
                                      "f_SiIIa_SiIII", "f_SiIIb_SiIII")}),
    "Metals_Ma2025": ("Metal model SiVid (Ma et al. 2025), as the DR1 Metals_Ma2025 variation.",
                      {"fid_cont": {"metal_model_type": "SiVid",
                                    **fixed("f_SiIIa_SiIIb", "s_SiIIa_SiIIb", "f_SiIIa_SiIII", "f_SiIIb_SiIII")},
                       "initial_sampling_values": {
                           "f_Lya_SiIII_0": 0.1, "f_Lya_SiIII_1": 0.1, "s_Lya_SiIII_0": 0.3,
                           "s_Lya_SiIII_1": 0.3, "f_Lya_SiII_0": 0.66, "f_Lya_SiII_1": 0.70,
                           "s_Lya_SiII_0": 0.52, "s_Lya_SiII_1": 0.52}}),
    # hires-specific
    "DESI_only": ("DESI DR1 alone, with the rest of the DR1 + hires setup.",
                  {"data_label": ["DESIY1_QMLE3"]}),
    "DESI_only_lace_mpg": ("DESI DR1 alone with the LaCE GP emulator on the MPG suite (the DR1 paper "
                           "emulator), with the rest of the DR1 + hires setup.",
                           {"data_label": ["DESIY1_QMLE3"], "emulator_label": "lace_mpg"}),
    "hires_only": ("Karacayli et al. (2022) alone; no resolution correction.",
                   {"data_label": [HIRES], "syst_data_labels": None, "fid_syst": NO_RESOLUTION}),
    "no_resolution": ("No DESI resolution correction (R_coeff fixed at 0).", {"fid_syst": NO_RESOLUTION}),
    "hires_kmax005": ("High-resolution P1D cut at k < 0.05 s/km (DESI stays at 0.07).",
                      {"kmax_ikms": None,
                       "reader_scale_cuts": {"DESIY1": {"kmax_ikms": 0.07},
                                             HIRES: {"kmax_ikms": 0.05}}}),
}

# data variations name their output folder by data label (as in DR1)
BY_DATA_LABEL = {"DESIY1_QMLE", "DESIY1_FFT3_dir"}


class _NoAliases(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (comment, overrides) in VARIATIONS.items():
        config = {"base_config": "../hires_forestflow.yaml", **overrides}
        data = "__".join(overrides.get("data_label", ["DESIY1_QMLE3", HIRES]))
        emulator = overrides.get("emulator_label", EMU)
        if name in BY_DATA_LABEL:
            config["out_folder"] = f"./{data}/global_opt/{emulator}"
        else:
            config["name_variation"] = name
            config["out_folder"] = f"./{data}/{name}/{emulator}"
        text = yaml.dump(config, Dumper=_NoAliases, sort_keys=False, default_flow_style=None)
        header = ("# Generated by scripts/configs/generate_hires_variations.py.\n"
                  "# DR1 + hires (ForestFlow) variation: the baseline is base_config; this file\n"
                  f"# only lists what changes. {comment}\n")
        (OUT_DIR / f"{name}.yaml").write_text(header + text)
    print(f"wrote {len(VARIATIONS)} files in {OUT_DIR}")


if __name__ == "__main__":
    main()
