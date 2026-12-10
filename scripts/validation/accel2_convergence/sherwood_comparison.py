"""Resolution and box-size convergence: ACCEL2 (grid) estimate against Sherwood (SPH).

Sherwood numbers are read by eye (about +-0.01-0.02) from Bolton et al. 2017 (MNRAS 464, 897),
Fig. A4 (mass resolution at L = 40 Mpc/h: 40-1024 and 40-512 against 40-2048) and Fig. A5 (box
at fixed mass resolution: 40-1024 and 20-512 against 80-2048). tau_eff is rescaled to the same
mean flux in all runs, so they compare with the mean-flux matched ACCEL2 ratio (case A).

L / N: Sherwood 2048 / 1024 / 512 at 40 Mpc/h = 20 / 39 / 78 kpc/h (M_gas 1.0e5 / 8.0e5 / 6.4e6
Msun/h); MPG (LaCE) 45 Mpc/h / 768 = 59 kpc/h (M_gas ~2.7e6), between 1024 and 512: 0.59 of the way
in log M_gas. ACCEL2 pair of the correction: 52 / 26 kpc/h (grid cells).

    python scripts/validation/accel2_convergence/sherwood_comparison.py   (from the cup1d repository)
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cup1d.theory.resolution_correction import log_correction

LOGK = np.array([-2.8, -2.5, -2.2, -2.0, -1.7, -1.5, -1.3, -1.1, -1.0, -0.85])
# P(coarse) / P(40-2048) - 1, Fig. A4
RES = {
    2: {"1024": [0, 0, 0, 0, 0, 0, -0.03, -0.05, -0.06, -0.07],
        "512": [-0.01, 0, 0, 0.01, 0, -0.01, -0.07, -0.13, -0.19, -0.15]},
    3: {"1024": [0.015, 0.01, 0.005, 0, -0.01, -0.02, -0.04, -0.06, -0.07, -0.09],
        "512": [0.06, 0.04, 0.02, 0, -0.05, -0.1, -0.16, -0.22, -0.26, -0.3]},
    4: {"1024": [0.025, 0.015, 0.01, 0, -0.02, -0.04, -0.06, -0.1, -0.12, -0.2],
        "512": [0.1, 0.08, 0.03, -0.01, -0.09, -0.18, -0.25, -0.38, -0.45, np.nan]},
    5: {"1024": [0.04, 0.03, 0.02, 0, -0.03, -0.05, -0.08, -0.12, -0.15, -0.2],
        "512": [0.17, 0.13, 0.05, -0.02, -0.12, -0.25, -0.38, -0.5, np.nan, np.nan]},
}
# P(smaller box) / P(80-2048) - 1 at fixed mass resolution, Fig. A5 (noisy to +-0.03 at log k > -2)
LOGK_BOX = np.array([-2.7, -2.5, -2.3, -2.1, -1.9])
BOX = {
    2: {"40": [0.05, 0.04, 0.05, 0.04, 0.0], "20": [np.nan, 0.15, 0.11, 0.05, 0.03]},
    3: {"40": [0.03, 0.03, 0.0, 0.02, -0.02], "20": [np.nan, 0.15, 0.07, 0.05, -0.02]},
    4: {"40": [0.04, 0.06, 0.0, 0.02, -0.01], "20": [0.17, 0.12, 0.04, 0.02, -0.02]},
    5: {"40": [0.03, 0.0, 0.0, 0.0, -0.02], "20": [0.1, 0.07, 0.02, 0.0, -0.03]},
}
W_MPG = 0.59  # MPG between Sherwood 1024 and 512 in log M_gas


def dkms_dmpc(z, h0=67.7, om=0.31):
    return h0 * np.sqrt(om * (1 + z) ** 3 + 1 - om) / (1 + z)


def main():
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for j, z in enumerate((2, 3, 4, 5)):
        ax = axes[0, j]
        k_kms = 10 ** LOGK
        k_mpc = k_kms * dkms_dmpc(z)
        r1024, r512 = np.array(RES[z]["1024"]), np.array(RES[z]["512"])
        ax.plot(LOGK, r1024, "o:", color="tab:red", ms=4, label="Sherwood 39/20 kpc/h (SPH)")
        ax.plot(LOGK, r512, "s--", color="tab:blue", ms=4, label="Sherwood 78/20 kpc/h (SPH)")
        ax.plot(LOGK, r1024 + W_MPG * (r512 - r1024), "-", color="k", lw=1.5,
                label="MPG 59 kpc/h, interpolated in log M_gas")
        kk = np.geomspace(10 ** -2.9, 10 ** -0.7, 200)
        for form, col, lab in (("accel2_r50_r25", "tab:green", "ACCEL2 52/26 kpc/h (grid), case A"),
                               ("accel2_r50_r25_samemf", "tab:olive", "ACCEL2 case B")):
            ax.plot(np.log10(kk), np.exp(-log_correction(kk * dkms_dmpc(z), z, form)) - 1, color=col, lw=1.2,
                    label=lab)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axvline(np.log10(0.07), color="0.6", ls=":", lw=0.8)
        ax.set_title(f"resolution, z = {z}", fontsize=10)
        ax.set_ylim(-0.55, 0.2)
        ax.set_xlabel("log k [s/km]")
        ax2 = axes[1, j]
        ax2.plot(LOGK_BOX, BOX[z]["40"], "o:", color="tab:red", ms=4, label="Sherwood 40/80 Mpc/h")
        ax2.plot(LOGK_BOX, BOX[z]["20"], "s--", color="tab:blue", ms=4, label="Sherwood 20/80 Mpc/h")
        ax2.axhspan(0.001, 0.006, color="tab:green", alpha=0.25, label="ACCEL2 160/320 Mpc/h (r50)")
        ax2.axhline(0, color="0.6", lw=0.6)
        ax2.axvline(np.log10(0.001 * dkms_dmpc(z) / dkms_dmpc(z)), color="w", lw=0)
        ax2.set_xlim(-3.0, -1.7)
        ax2.set_ylim(-0.08, 0.22)
        ax2.set_title(f"box size, z = {z}", fontsize=10)
        ax2.set_xlabel("log k [s/km]")
    axes[0, 0].set_ylabel("P(coarse) / P(fine) − 1")
    axes[1, 0].set_ylabel("P(small box) / P(large box) − 1")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    axes[1, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Resolution and box size: Sherwood (Bolton+17, Figs. A4, A5; read by eye) vs ACCEL2 estimate; "
                 "dotted: hires k_max", fontsize=10)
    fig.tight_layout()
    fig.savefig("scripts/validation/accel2_convergence/sherwood_comparison.png", dpi=110)
    for z in (2, 3, 4, 5):
        for lk in (-2.0, -1.5, -1.2):
            i = int(np.argmin(abs(LOGK - lk)))
            k = 10 ** LOGK[i] * dkms_dmpc(z)
            mpg = RES[z]["1024"][i] + W_MPG * (RES[z]["512"][i] - RES[z]["1024"][i])
            a = np.exp(-log_correction(np.array([k]), z, "accel2_r50_r25"))[0] - 1
            print(f"z={z} log k={LOGK[i]:+.1f} (k={k:.2f}/Mpc): MPG/2048 (SPH) {mpg:+.3f}  ACCEL2 52/26 {a:+.3f}")


if __name__ == "__main__":
    main()
