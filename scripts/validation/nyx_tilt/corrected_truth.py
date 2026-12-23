"""Delta2_star and n_star of Nyx simulations if their ICs hold k^(2 n_s - 1) at the same sigma8 (n_s applied twice).

The effect is the factor k^(n_s - 1) on the linear power, renormalized to the same sigma8, so only the shifts are computed.
The first lines reproduce the shifts of the collaborator's table (simulated - intended) as a check.
"""
import os

import camb
import numpy as np
from lace.configuration import NYX_FILE_STEM, get_nyx_path

cosmo = np.load(os.path.join(get_nyx_path(), f"nyx_emu_cosmo_{NYX_FILE_STEM}.npy"), allow_pickle=True)
cosmo = {c["sim_label"]: c for c in cosmo} if cosmo.ndim else cosmo.item()
TABLE = {"nyx_0": (-0.1054, -0.0553), "nyx_7": (-0.2387, -0.1375), "nyx_12": (0.2110, 0.1071)}


def window(x):
    return 3 * (np.sin(x) - x * np.cos(x)) / x**3


def shift(c):
    ns, h, om = float(c["n_s"]), float(c["h"]) if "h" in c else float(c["H_0"]) / 100, float(c["omega_m"]) if "omega_m" in c \
        else float(c["Omega_m"]) * (float(c["H_0"]) / 100) ** 2
    p = camb.set_params(H0=100 * h, ombh2=0.0224, omch2=om - 0.0224, mnu=0, ns=ns, As=2e-9, tau=0.06, lmax=100, WantTransfer=True,
                        kmax=20, redshifts=[0.0])
    k, _, pk = camb.get_results(p).get_linear_matter_power_spectrum(hubble_units=False, k_hunit=False)
    x = np.linspace(np.log(1e-4), np.log(15), 6000)
    pk, k = np.exp(np.interp(x, np.log(k), np.log(pk[0]))), np.exp(x)
    weight = k**3 * pk * window(8 / h * k) ** 2
    norm = weight.sum() / (weight * k ** (ns - 1)).sum()
    kstar = 0.009 * 100 * np.sqrt(om * 4**3 + h**2 - om) / 4  # s/km to 1/Mpc at z = 3
    return norm * kstar ** (ns - 1) - 1, ns - 1


for s in ("nyx_0", "nyx_7", "nyx_12", "nyx_central", "nyx_seed", "nyx_cgan_base", "nyx_cgan_val", "accel2"):
    c = cosmo[s]["cosmo_params"]
    if "n_s" not in c:
        print(s, "no n_s")
        continue
    a, b = shift(c)
    star = cosmo[s]["star_params"]
    print(f"{s:14s} n_s {float(c['n_s']):.4f}: Delta2_star {star['Delta2_star']:.4f} -> {star['Delta2_star'] * (1 + a):.4f} ({a:+.4f}), "
          f"n_star {star['n_star']:.4f} -> {star['n_star'] + b:.4f} ({b:+.4f})", "table:" + str(TABLE[s]) if s in TABLE else "")
