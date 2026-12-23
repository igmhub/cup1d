"""IGM priors ``prior_range: training`` and the sampled heating u0 (forest_mpg7p_u0)."""
import numpy as np

from cup1d.emulator.hull import TrainingDomain
from cup1d.emulator.utils_sims import get_training_hc
from cup1d.models.igm.model_igm import IGM

FAMILIES = {"tau_eff": ("mF", "exp"), "sigT_kms": ("sigT_Mpc", "const"), "gamma": ("gamma", "const"),
            "kF_kms": ("kF_Mpc", "const"), "u0_eV_per_mp": ("u0_eV_per_mp", "const")}
NODES = np.linspace(2.2, 4.2, 4)


def _igm():
    pars = {"prior_range": "training"}
    for family, (_, otype) in FAMILIES.items():
        pars.update({family: [0.0 if otype == "exp" else 1.0] * 4, family + "_ztype": "interp_lin",
                     family + "_otype": otype, family + "_znodes": NODES})
    return IGM([f"{f}_{i}" for f in FAMILIES for i in range(4)], pars)


def test_prior_is_the_training_range_at_every_node():
    names, points = get_training_hc("mpg_u0")[:2]
    igm = _igm()
    history = igm.igm_hist_mpg["mpg_central"]
    order = np.argsort(history["z"])
    for family, (name, otype) in FAMILIES.items():
        column = points[:, names.index(name)].astype(float)
        column = -np.log(column) if name == "mF" else column
        pad = 0.05 * np.ptp(column)
        model = next(m for m in igm.models.values() if family in m.list_coeffs)
        reference = np.interp(NODES, history["z"][order], history["tau_eff" if name == "mF" else name][order])
        for i, fiducial in enumerate(reference):
            par = model.params[f"{family}_{i}"]
            bounds = np.array([par["min_value"], par["max_value"]])
            bounds = fiducial * (np.exp(bounds) if otype == "exp" else bounds)
            np.testing.assert_allclose(bounds, [max(column.min() - pad, column.min() / 2), column.max() + pad], rtol=0.02)  # the fiducial is the quadratic fit of the history


def test_heating_history_and_hull():
    igm = _igm()
    history = igm.igm_hist_mpg["mpg_central"]
    np.testing.assert_allclose(igm.models["P_model"].get_u0(3.0), history["u0_eV_per_mp"][np.isclose(history["z"], 3)][0], rtol=0.01)
    names, points = get_training_hc("mpg_u0")[:2]
    domain = TrainingDomain("mpg_u0", [3.0], margin=0.05)
    assert domain.params == names and len(domain.hull.hulls) == 21
    assert all(domain.inside({n: [v] for n, v in zip(names, row)}) for row in points[::50])
    outside = dict(zip(names, points[0]))
    outside["n_p"] = -2.40  # the cosmology is checked too
    assert not domain.inside({n: [v] for n, v in outside.items()})
