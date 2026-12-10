"""nyx_central (DR1, production setup): mock / IGM-only best fit - 1, per redshift, lace_mpg and forest_mpg_gp.

IGM-only fits: cosmology and contaminants at the truth, IGM free (mock_table.sh nyx_central none igm dr1
[lace_mpg]). Overlaid: the Sherwood SPH resolution correction exp(S) - 1 (cup1d.theory.resolution_correction,
"sherwood_sph": P1D at high resolution / at the MPG resolution), the cosmic variance of the smoothed mock
(grey, +-1 sigma from the diagonal of $SCRATCH/cv_covariance_v3_dr1cont/nyx_central_DESIY1_QMLE3.npz) and the
DR1 data error (dotted, diagonal of the data covariance), and the single- to two-fluid IC correction
(nyx_team) as applied to the mock (1/r - 1, solid purple) and inverted (r - 1, dashed).
Run with env lace from the cup1d repository: python scripts/validation/mocks_dr1cont/plot_igm_only_residuals.py
"""

import glob
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
from cup1d.inference import Analysis
from cup1d.p1ds.synthetic.single_fluid_ic import single_fluid_ic_ratio
from cup1d.theory.resolution_correction import log_correction
from lace.cosmo.cosmology import Cosmology

S = os.environ["SCRATCH"]
RUNS = {"lace_mpg": f"{S}/mock_table/nyx_central_none_igm_dr1_lace_mpg",
        "forest_mpg_gp": f"{S}/mock_table/nyx_central_none_igm_dr1"}
COLORS = {"lace_mpg": "#2a6fbb", "forest_mpg_gp": "#d1495b"}
CV = f"{S}/cv_covariance_v3_dr1cont/nyx_central_DESIY1_QMLE3.npz"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def residuals(folder):
    """{z: (k_kms, mock/model - 1, data sigma / mock)} at the minimizer point, and chi2."""
    path = glob.glob(f"{folder}/*/global_opt/*/chain_1/minimizer_results.npy")[0]
    an = Analysis.from_results(path)
    like, fitter = an.like, an.fitter
    best = fitter.parameters_from_sampling_point(fitter.mle_cube)
    pred = like.get_p1d_kms(best, apply_hull=False)[0]
    pred = list(pred.values())[0] if isinstance(pred, dict) else pred[0]
    data = like.data[0] if isinstance(like.data, (list, tuple)) else list(like.data.values())[0]
    out = {}
    for iz, z in enumerate(data.z):
        k = np.asarray(data.k_ikms[iz]); p = np.asarray(data.P1D_kms[iz])
        sig = np.sqrt(np.diag(np.asarray(data.cov_P1D_kms[iz])))
        out[round(float(z), 2)] = (k, p / np.asarray(pred[iz]) - 1, sig / p, p)
    return out, fitter.mle_chi2


def main():
    res = {}
    for emu, folder in RUNS.items():
        res[emu] = residuals(folder)
        print(f"{emu}: IGM-only chi2 {res[emu][1]:.2f}")
    cv = np.load(CV)
    zs = sorted(res["forest_mpg_gp"][0])
    cosmo = Cosmology(cosmo_label="nyx_central")
    nc = 4
    nr = int(np.ceil(len(zs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(16, 3.3 * nr), sharex=True, sharey=True)
    axs = axs.ravel()
    for ax, z in zip(axs, zs):
        k, _, sig, p = res["forest_mpg_gp"][0][z]
        m = np.isclose(cv["full_zs"], z, atol=1e-3)
        kc = cv["full_k_ikms"][m]
        sc = np.sqrt(np.diag(cv["cov"])[m]) / np.interp(kc, k, p)
        ax.fill_between(kc, -100 * sc, 100 * sc, color="0.82", lw=0, label="cosmic variance (smoothed mock)")
        ax.plot(k, 100 * sig, ":", color="0.35", lw=1, label="DR1 data σ")
        ax.plot(k, -100 * sig, ":", color="0.35", lw=1)
        kmpc = k * float(np.atleast_1d(cosmo.get_dkms_dMpc(z))[0])
        ax.plot(k, 100 * (np.exp(log_correction(kmpc, z, "sherwood_sph")) - 1), color="#3c9d5d", lw=1.6,
                label="Sherwood SPH resolution corr.")
        r_ic = single_fluid_ic_ratio(k, z, "nyx_team")  # P1D(single) / P1D(two-fluid); mock = sim / r_ic
        ax.plot(k, 100 * (1 / r_ic - 1), color="#8e5cc4", lw=1.6, label="IC correction applied to the mock (1/r − 1)")
        ax.plot(k, 100 * (r_ic - 1), color="#8e5cc4", lw=1.2, ls="--", label="IC correction inverse (r − 1)")
        for emu in RUNS:
            kk, r, _, _ = res[emu][0][z]
            ax.plot(kk, 100 * r, "o-", ms=2.5, lw=1.2, color=COLORS[emu], label=f"mock / IGM-only fit − 1, {emu}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_title(f"z = {z:.1f}", fontsize=10)
    for ax in axs[len(zs):]:
        ax.axis("off")
    for ax in axs[::nc]:
        ax.set_ylabel("[%]")
    for ax in axs[-nc:]:
        ax.set_xlabel(r"$k$ [s/km]")
    axs[0].set_ylim(-6, 6)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"nyx_central, DR1, cosmology and contaminants at the truth, IGM free "
                 f"(χ² lace_mpg {res['lace_mpg'][1]:.1f}, forest_mpg_gp {res['forest_mpg_gp'][1]:.1f})", y=1.05)
    fig.tight_layout()
    fig.savefig(f"{OUT}/igm_only_residuals_nyx_central.png", dpi=110, bbox_inches="tight")
    fig.savefig(f"{OUT}/igm_only_residuals_nyx_central.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
