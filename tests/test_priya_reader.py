"""The PRIYA reader is consistent with the simulation's own cosmology."""

import numpy as np
import pytest

from cup1d.p1ds.synthetic.data_priya import PRIYA_SIMS, load_data, priya_params
from cup1d.theory.cosmology import set_cosmo


@pytest.mark.parametrize("sim_label", PRIYA_SIMS)
def test_priya_units_match_cosmology(sim_label):
    records = load_data(sim_label)
    zs = np.array([r["z"] for r in records])
    np.testing.assert_allclose(zs, np.arange(2.2, 4.61, 0.2))

    # H(z)/(1+z) recovered from the simulation's k grids against CAMB
    cosmo = set_cosmo(sim_label)
    dkms = np.array([r["dkms_diMpc"] for r in records])
    np.testing.assert_allclose(dkms, cosmo.get_dkms_dMpc(zs), rtol=2e-3)

    # Ap is the primordial power at 2 pi / 8 per Mpc
    p, prim = priya_params(sim_label), cosmo.get_primordial_params()
    np.testing.assert_allclose(prim["As"] * (2 * np.pi / 8 / 0.05) ** (prim["ns"] - 1), p["Ap"], rtol=1e-6)


def test_priya_mean_flux_selection():
    low, high = load_data("priya_0", tau0=0.7), load_data("priya_0", tau0=1.3)
    for a, b in zip(low, high):
        assert a["val_scaling"] < b["val_scaling"] and a["mF"] > b["mF"]
        assert a["P1D_Mpc"][0] < b["P1D_Mpc"][0]  # more absorption, more large-scale power
    with pytest.raises(ValueError):
        load_data("priya_3")
