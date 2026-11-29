"""Line geometry shared by the silicon metal models.

The atomic data (rest wavelengths, oscillator strengths) and the speed of
light are those of :mod:`cup1d.constants`.
"""

import numpy as np

from cup1d.constants import LINE_WAVELENGTHS_A, OSCILLATOR_STRENGTHS, SPEED_OF_LIGHT_KMS

C_KMS = SPEED_OF_LIGHT_KMS


def vel_diff(lambda1, lambda2):
    """Convert two rest wavelengths into their velocity separation.

    Wavelength inputs share any length unit; the returned absolute separation
    is in km/s using the logarithmic Doppler convention.
    """
    return np.abs(np.log(lambda2 / lambda1)) * C_KMS


def rstrength(lambda1, lambda2, f1, f2):
    """Return the optically-thin wavelength--oscillator-strength ratio."""
    return (lambda1 * f1) / (lambda2 * f2)


def line_data(lines):
    """Rest wavelengths and oscillator strengths of a set of transitions.

    Parameters
    ----------
    lines : sequence of str
        Keys of :data:`cup1d.constants.LINE_WAVELENGTHS_A` (``Lya`` has no
        oscillator strength entry and is returned only in the wavelengths).

    Returns
    -------
    wavelengths, strengths : dict
        Rest wavelengths in Angstrom and oscillator strengths, in the order
        of ``lines``.
    """
    wavelengths = {line: LINE_WAVELENGTHS_A[line] for line in lines}
    strengths = {line: OSCILLATOR_STRENGTHS[line] for line in lines if line in OSCILLATOR_STRENGTHS}
    return wavelengths, strengths
