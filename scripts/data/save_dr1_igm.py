#!/usr/bin/env python
"""Store the DESI DR1 IGM posterior in velocity units, ``data/dr1_igm.npz``.

The Chaves-Montero+26 (DESI DR1 P1D) samples behind ForestFlow's IGM priors
hold the mean flux and gamma, but the thermal broadening and pressure scale in
comoving units (``sigT_Mpc``, ``kF_Mpc``). They are converted once to
``sigT_kms``, ``T0`` (10^4 K) and ``kF_kms`` with ``H(z)/(1+z)`` of the fiducial
cosmology (the CM2026 default, that of the DR1 analysis), so that
:func:`cup1d.postprocessing.posterior.histories.load_dr1_igm` returns every
quantity without ForestFlow or a cosmology.

    python scripts/data/save_dr1_igm.py [--cosmo_label Planck18_wonu]
"""

import argparse
from pathlib import Path

import numpy as np


def main():
    """Convert the ForestFlow DR1 samples and write the file."""
    from forestflow.priors import get_IGM_priors
    from lace.cosmo import thermal_broadening
    from lace.cosmo.cosmology import Cosmology

    from cup1d.utils.utils import get_path_repo

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cosmo_label", default="Planck18_wonu",
                        help="cosmology of the Mpc -> km/s conversion")
    parser.add_argument("--out", default=None, help="output file (default: <cup1d>/data/dr1_igm.npz)")
    arguments = parser.parse_args()

    _, raw = get_IGM_priors(3.0, return_all=True)
    z = np.asarray(raw["zs"], dtype=float)
    cosmo = Cosmology(cosmo_label=arguments.cosmo_label)
    dkms_dMpc = np.array([float(np.atleast_1d(cosmo.get_dkms_dMpc(zi))[0]) for zi in z])
    sigT_kms = np.asarray(raw["sigT_Mpc"]) * dkms_dMpc[None, :]
    out = {
        "z": z,
        "mF": np.asarray(raw["mF"]),
        "tau_eff": -np.log(np.asarray(raw["mF"])),
        "gamma": np.asarray(raw["gamma"]),
        "sigT_kms": sigT_kms,
        "T0": thermal_broadening.T0_from_broadening_kms(sigT_kms) / 1e4,
        "kF_kms": np.asarray(raw["kF_Mpc"]) / dkms_dMpc[None, :],
    }
    path = Path(arguments.out) if arguments.out else Path(get_path_repo("cup1d")) / "data" / "dr1_igm.npz"
    np.savez(path, cosmo_label=arguments.cosmo_label, **out)
    print(f"wrote {path}: z = {z.min():.1f}-{z.max():.1f} ({len(z)}), {len(out['mF'])} samples, "
          f"conversion with {arguments.cosmo_label}")
    for name in ("mF", "T0", "gamma", "kF_kms"):
        low, mid, high = np.percentile(out[name], [16, 50, 84], axis=0)
        print(f"  {name:7s} z={z[0]:.1f}: {mid[0]:.4f} -{mid[0] - low[0]:.4f} +{high[0] - mid[0]:.4f}"
              f"   z={z[-1]:.1f}: {mid[-1]:.4f} -{mid[-1] - low[-1]:.4f} +{high[-1] - mid[-1]:.4f}")


if __name__ == "__main__":
    main()
