"""One MPG box: the P1D versions a mock can be built from, as ratios to the raw simulation P1D.

Per snapshot (central thermal history), on the archive k grid (no interpolation):
  - LaCE-smoothed: the normal mock (CH24_mpgcen_gpr smoothing, blended to the raw P1D between 0.7 and
    0.95 kmax as in cup1d BaseMockP1D);
  - Arinyo best fit (arinyo_fixp3d, the forest_mpg_gp training target);
  - forest_mpg_gp at the true inputs;
  - raw simulation x polynomial-smoothed (sim / Arinyo) (the "full" residual-injection mock).
Shaded: k beyond DESI DR1 at that z (velocity cut 0.5 x Nyquist of 0.8 A pixels, approx.).
Run with env lace: python plot_mpg_p1d_versions.py [sim]
"""

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
from cup1d.p1ds.synthetic.base_p1d_mock import SMOOTH_BLEND
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator import load_emulator
from forestflow.model import ArinyoModel
from lace.cosmo import cosmology
from lace.emulator.emulator_manager import set_emulator
from lace.emulator.smoothing_manager import apply_smoothing

from make_arinyo_residual_mocks import IN, smooth_ratio, snapshots


def main(sim, out):
    arch = GadgetArchive3D(postproc="Cabayol23_fixp3d")
    emu = load_emulator()
    lace_emu = set_emulator("CH24_mpgcen_gpr")
    snaps = snapshots(arch, sim)
    m = ArinyoModel(cosmology.Cosmology(snaps[0]["cosmo_params"]))
    snaps = sorted(snaps, key=lambda e: e["z"])
    nz = len(snaps)
    nc = 4
    fig, axs = plt.subplots(int(np.ceil(nz / nc)), nc, figsize=(16, 3.4 * np.ceil(nz / nc)), sharex=True, sharey=True)
    axs = axs.ravel()
    print(f"{sim}: mean ratio to the raw simulation [%], k < 1 / 1-3 / 3-5 per Mpc")
    for ax, e in zip(axs, snaps):
        z = float(e["z"])
        k = np.asarray(e["k_iMpc"], float)
        ok = (k > 0) & (k < 8)
        k = k[ok]
        p_sim = np.asarray(e["P1D_Mpc"], float)[ok]
        lin = m.linear.get_linear_theory(z)
        p_ari = m.P1D_Mpc(lin, z, k, e["arinyo_fixp3d"])
        p_gp = m.P1D_Mpc(lin, z, k, emu.evaluate({p: e[p] for p in IN}))
        d = {"k_iMpc": np.asarray(e["k_iMpc"], float), "P1D_Mpc": np.asarray(e["P1D_Mpc"], float)}
        for p in IN + ["z", "mF"]:
            d[p] = e[p]
        apply_smoothing(lace_emu, d, fprint=lambda *a: None)
        sm = np.asarray(d["P1D_Mpc_smooth"], float)[ok]
        lo_, hi_ = SMOOTH_BLEND[0] * lace_emu.kmax_Mpc, SMOOTH_BLEND[1] * lace_emu.kmax_Mpc
        w = np.clip((k - lo_) / (hi_ - lo_), 0, 1)
        p_lace = (1 - w) * sm + w * p_sim
        p_full = p_ari * smooth_ratio(k, p_sim / p_ari)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.plot(k, 100 * (p_sim / p_sim - 1), color="0.6", lw=0.8)
        ax.plot(k, 100 * (p_lace / p_sim - 1), color="#2a9d5c", lw=1.6, label="LaCE-smoothed (normal mock)")
        ax.plot(k, 100 * (p_ari / p_sim - 1), color="#c0392b", lw=1.6, label="Arinyo best fit")
        ax.plot(k, 100 * (p_gp / p_sim - 1), color="#e0a21b", lw=1.0, ls="--", label="forest_mpg_gp (true inputs)")
        ax.plot(k, 100 * (p_full / p_sim - 1), color="#3f7fbf", lw=1.2, label="Arinyo x smoothed residual")
        dv = 2.99792458e5 * 0.8 / (1215.67 * (1 + z))  # km/s per 0.8 A pixel
        kmax_kms = 0.5 * np.pi / dv
        kmax_Mpc = kmax_kms * e.get("dkms_dMpc", 100 * np.sqrt(0.31 * (1 + z) ** 3 + 0.69) / (1 + z))
        ax.axvspan(kmax_Mpc, 8, color="0.92", zorder=0)
        ax.set_xscale("log")
        ax.set_title(f"z = {z:.2f}", fontsize=10)
        b = [(k < 1), (k >= 1) & (k < 3), (k >= 3) & (k < 5)]
        print(f"z={z:.2f} LaCE " + " ".join(f"{100 * np.mean(p_lace[x] / p_sim[x] - 1):+.2f}" for x in b)
              + " | Arinyo " + " ".join(f"{100 * np.mean(p_ari[x] / p_sim[x] - 1):+.2f}" for x in b)
              + " | GP/Arinyo rms " + f"{100 * np.sqrt(np.mean((p_gp / p_ari - 1) ** 2)):.3f}")
    for ax in axs[nz:]:
        ax.axis("off")
    for ax in axs[::nc]:
        ax.set_ylabel("ratio to raw simulation − 1 [%]")
    for ax in axs[-nc:]:
        ax.set_xlabel(r"$k$ [1/Mpc]")
    axs[0].set_ylim(-6, 6)
    axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{sim}: P1D versions relative to the raw simulation (grey band: beyond DESI DR1 k range, approx.)", y=1.0)
    fig.tight_layout()
    fig.savefig(f"{out}/p1d_versions_{sim}.png", dpi=110, bbox_inches="tight")
    fig.savefig(f"{out}/p1d_versions_{sim}.pdf", bbox_inches="tight")


if __name__ == "__main__":
    sim = sys.argv[1] if len(sys.argv) > 1 else "mpg_18"
    main(sim, os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
