"""The Arinyo model without an emulator (``emulator_label: arinyo_direct``).

ForestFlow's ``forest_mpg_gp`` maps cosmology and IGM inputs to the eight
Arinyo coefficients with a Gaussian process; ``arinyo_direct`` fits those
coefficients directly as redshift histories
(:class:`cup1d.models.arinyo.ArinyoHistories`). The P3D model, the linear
power of each sampled cosmology and the k-mu projection to P1D are those of
ForestFlow; there is no training hull and no IGM parameter.
"""

import numpy as np

# ForestFlow's Arinyo coefficients, in the order of its GP outputs
ARINYO_LABELS = ("bias", "bias_eta", "q1", "q2", "kvav", "av", "bv", "kp")
# inputs of the "emulator": the compressed linear power and mean flux (blobs,
# metal contaminants and the physical checks), then the coefficients
DIRECT_INPUTS = ("Delta2_p", "n_p", "mF") + ARINYO_LABELS
# the bundle whose linear-power machinery, k range, training suite (cosmology
# priors) and leave-one-out covariance are reused
BASE_BUNDLE = "forest_mpg_gp"


def arinyo_direct_model():
    """ForestFlow ``P1DEmulator`` that reads the Arinyo coefficients from its inputs.

    Built on the ``forest_mpg_gp`` bundle (its GP is loaded but not used):
    ``emulator_label`` stays ``forest_mpg_gp``, so the emulator covariance of
    the likelihood is the same as for the emulator fit (open question: the
    Arinyo model has no GP error, but it keeps the Arinyo-to-simulation one).
    """
    from forestflow.emulator import P1DEmulator

    class ArinyoDirectP1D(P1DEmulator):
        def __init__(self):
            super().__init__(name_emu=BASE_BUNDLE)
            self.emu_params = list(DIRECT_INPUTS)

        def evaluate_arinyo(self, emulator_parameters):
            """The coefficients themselves (any shape)."""
            return {name: np.asarray(emulator_parameters[name], dtype=float) for name in ARINYO_LABELS}

    return ArinyoDirectP1D()
