"""IGM measurements from the literature (Gaikwad+21, Turner+24) in cup1d conventions.

Used for the literature fiducial IGM histories (:mod:`cup1d.models.igm.model_igm`)
and in figures (:func:`cup1d.postprocessing.literature.literature_igm`).
"""

import numpy as np
from lace.cosmo.thermal_broadening import thermal_broadening_kms


def literature_igm_measurements():
    # Gaikwad+21 and Turner+24
    """Return external IGM measurements in cup1d model conventions.

    Returns
    -------
    dict
        Literature measurements keyed by source, with redshift, mean flux,
        temperature, thermal-width, slope, and propagated one-sigma errors.
        Temperatures are converted to the IGM-model convention where needed.
    """
    z = np.array([2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8])

    # mean transmitted flux
    Fmean = np.array(
        [
            0.8690,
            0.8261,
            0.7919,
            0.7665,
            0.7398,
            0.7105,
            0.6731,
            0.5927,
            0.5320,
            0.4695,
        ]
    )

    # uncertainty on mean transmitted flux
    dFmean = np.array(
        [
            0.0214,
            0.0206,
            0.0210,
            0.0216,
            0.0212,
            0.0213,
            0.0223,
            0.0247,
            0.0280,
            0.0278,
        ]
    )

    T0 = (
        np.array([9500, 11000, 12750, 13500, 14750, 14750, 12750, 11250, 10250, 9250])
        / 1e4
    )
    dT0 = np.array([1393, 1028, 1132, 1390, 1341, 1322, 1493, 1125, 1070, 876]) / 1e4

    # gamma and its uncertainty
    gamma = np.array(
        [1.500, 1.425, 1.325, 1.275, 1.250, 1.225, 1.275, 1.350, 1.400, 1.525]
    )
    dgamma = np.array(
        [0.096, 0.133, 0.122, 0.122, 0.109, 0.120, 0.129, 0.108, 0.101, 0.140]
    )

    gal21 = {
        "z": z,
        "mF": Fmean,
        "mF_err": dFmean,
        "T0": T0,
        "T0_err": dT0,
        "gamma": gamma,
        "gamma_err": dgamma,
    }
    # Derived quantities use the same conventions as the IGM model. Error
    # propagation is first order: tau_eff = -ln(mean flux), and thermal
    # broadening is proportional to sqrt(T0).
    gal21["tau_eff"] = -np.log(gal21["mF"])
    gal21["tau_eff_err"] = gal21["mF_err"] / gal21["mF"]
    gal21["sigT_kms"] = thermal_broadening_kms(gal21["T0"] * 1e4)
    gal21["sigT_kms_err"] = (
        gal21["sigT_kms"] * gal21["T0_err"] / (2 * gal21["T0"])
    )

    # Turner 2024
    z_tu24 = np.array(
        [
            2.05,
            2.15,
            2.25,
            2.35,
            2.45,
            2.55,
            2.65,
            2.75,
            2.85,
            2.95,
            3.05,
            3.15,
            3.25,
            3.35,
            3.45,
            3.55,
            3.65,
            3.75,
            3.85,
            3.95,
            4.05,
            4.15,
        ]
    )

    mF_tu24 = np.exp(
        -np.array(
            [
                0.147,
                0.158,
                0.179,
                0.200,
                0.226,
                0.235,
                0.268,
                0.292,
                0.316,
                0.342,
                0.373,
                0.410,
                0.455,
                0.498,
                0.527,
                0.579,
                0.638,
                0.694,
                0.770,
                0.830,
                0.854,
                0.928,
            ]
        )
    )
    emF_tu24 = np.array(
        [
            0.012,
            0.012,
            0.015,
            0.016,
            0.016,
            0.018,
            0.019,
            0.020,
            0.021,
            0.022,
            0.023,
            0.023,
            0.022,
            0.025,
            0.030,
            0.032,
            0.031,
            0.032,
            0.033,
            0.034,
            0.036,
            0.039,
        ]
    )

    tu24 = {"z": z_tu24, "mF": mF_tu24, "mF_err": emF_tu24}
    tu24["tau_eff"] = -np.log(tu24["mF"])
    tu24["tau_eff_err"] = tu24["mF_err"] / tu24["mF"]

    return gal21, tu24
