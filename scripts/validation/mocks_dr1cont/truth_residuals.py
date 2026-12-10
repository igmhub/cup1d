"""Residuals of the null mocks at their truth, against the data and emulator errors.

For each mock: (mock / model - 1) at the true cosmology, null contaminants and
the IGM truth (single boxes: the 4-node fit of $SCRATCH/igm_truth_jointcov/<sim>,
MPG: the simulation's own), per redshift, for DR1 (dots) and hires (squares);
bands: +-1 sigma of the data (stat + syst, grey) and of the emulator (blue);
thin lines: three MPG leave-one-out residuals projected on the same grid (what
the emulator covariance is made of). Writes residuals_<sim>.png here.

    python scripts/validation/mocks_dr1cont/truth_residuals.py nyx_central [...]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cosmic_variance"))


def main(sim):
    from igm_truth import match_histories
    from cup1d.configuration import Args
    from cup1d.inference import Analysis
    from cup1d.likelihood.likelihood import emulator_covariance_path
    from lace.conventions import canonicalize_unit_keys

    cfg = f"configs/mocks/{sim}/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp.yaml"
    a = Analysis(Args.from_yaml(cfg, verbose=False, path_out=os.path.expandvars("$SCRATCH/mocks_dr1cont_check"),
                                out_folder=None), out_folder=None)
    fitter, like = a.fitter, a.like
    truth = like.truth["like_params"]
    pars = fitter.initial_parameters()
    for name in pars:
        value = truth.get(name)
        if value is not None and np.isfinite(value):
            pars[name]["value"] = float(np.clip(value, pars[name]["min_value"], pars[name]["max_value"]))
    truth_file = Path(os.path.expandvars(f"$SCRATCH/igm_truth_jointcov/{sim}/igm_truth.json"))
    if not sim.startswith("mpg"):
        start = [f for f in json.loads(truth_file.read_text())["fits"] if f["n_nodes"] == 4][0]
        pars = match_histories(fitter, start, pars)
    point = {n: p["value"] for n, p in pars.items()}
    model = like.get_p1d_kms(point, apply_hull=False)[0]
    emu = canonicalize_unit_keys(np.load(emulator_covariance_path(like.theory.emulator), allow_pickle=True).item())
    rel_l1o = np.asarray(emu["rel_diff"]).reshape(len(emu["rel_diff"]), -1)
    keys = like.joint_keys
    zs = np.unique(np.concatenate([like.data[k].full_zs for k in keys]))
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(len(zs) / ncol)), ncol, figsize=(13, 9), sharex=True, sharey=True)
    axes = axes.ravel()
    chi2 = like.get_chi2(point)
    for key, marker in zip(keys, ("o", "s")):
        d = like.data[key]
        p_model = np.concatenate(model[key])
        rel = d.full_P1D_kms / p_model - 1
        sig_data = np.sqrt(np.diag(like.full_cov_P1D_kms[key] - like.emu_full_cov_P1D_kms[key])) / p_model
        sig_emu = np.sqrt(np.diag(like.emu_full_cov_P1D_kms[key])) / p_model
        w, s, f = like._emu_full_projection[key]
        l1o = (w @ rel_l1o[[3, 12, 28]].T).T * (s * f / p_model)[None, :]
        for iz, z in enumerate(zs):
            m = np.isclose(d.full_zs, z)
            if not m.any():
                continue
            ax = axes[iz]
            k = d.full_k_ikms[m]
            o = np.argsort(k)
            ax.fill_between(k[o], -sig_data[m][o], sig_data[m][o], color="0.85", lw=0)
            ax.fill_between(k[o], -sig_emu[m][o], sig_emu[m][o], color="tab:blue", alpha=0.25, lw=0)
            for line in l1o:
                ax.plot(k[o], line[m][o], color="tab:blue", lw=0.6, alpha=0.7)
            ax.plot(k[o], rel[m][o], marker, ms=2.5, color="tab:red" if marker == "o" else "k", ls="-", lw=0.6)
            ax.axhline(0, color="0.4", lw=0.5)
            ax.set_title(f"z = {z:.1f}", fontsize=9)
    for ax in axes[len(zs):]:
        ax.axis("off")
    axes[0].set_xscale("log")
    axes[0].set_ylim(-0.06, 0.06)
    for ax in axes[-ncol:]:
        ax.set_xlabel("k [s/km]")
    fig.suptitle(f"{sim}: null mock / model at its truth - 1 (red: DR1, black: hires), chi2 at truth {chi2:.1f}\n"
                 "grey: data 1 sigma; blue band: emulator 1 sigma; thin blue: 3 MPG leave-one-out residuals",
                 fontsize=10)
    fig.tight_layout()
    out = HERE / f"residuals_{sim}.png"
    fig.savefig(out, dpi=110)
    print(f"RES {sim}: chi2 at truth {chi2:.2f}, {out}")


if __name__ == "__main__":
    for sim in sys.argv[1:]:
        main(sim)
