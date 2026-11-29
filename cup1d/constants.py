"""Physical constants and atomic line data used across cup1d.

These are physics, not configuration: they never come from the YAML. Every
module needing the speed of light, a rest wavelength or an oscillator
strength imports it from here, so that all models use the same numbers.

Attributes
----------
SPEED_OF_LIGHT_KMS : float
    Speed of light in km/s.
LYA_WAVELENGTH_A : float
    Rest wavelength of Lyman-alpha in Angstrom.
LINE_WAVELENGTHS_A : dict of str to float
    Rest wavelengths in Angstrom of Lyman-alpha (``Lya``) and the silicon
    transitions entering the P1D: SiIII(1207) (``SiIII``), SiII(1190)
    (``SiIIa``), SiII(1193) (``SiIIb``) and SiII(1260) (``SiIIc``).
OSCILLATOR_STRENGTHS : dict of str to float
    Oscillator strengths of the silicon transitions, keyed as
    ``LINE_WAVELENGTHS_A``.
DESI_PIXEL_WIDTH_A : float
    Wavelength pixel width of the DESI spectra in Angstrom (Nyquist scale of
    the DESI P1D measurements and width of the resolution correction).
"""

SPEED_OF_LIGHT_KMS = 299792.458

LYA_WAVELENGTH_A = 1215.67

LINE_WAVELENGTHS_A = {
    "Lya": LYA_WAVELENGTH_A,
    "SiIII": 1206.51,
    "SiIIa": 1190.42,
    "SiIIb": 1193.28,
    "SiIIc": 1260.42,
}

OSCILLATOR_STRENGTHS = {
    "SiIII": 1.67,
    "SiIIa": 0.277,
    "SiIIb": 0.575,
    "SiIIc": 1.22,
}

DESI_PIXEL_WIDTH_A = 0.8


def pixel_velocity_width_kms(z, pixel_width_A=DESI_PIXEL_WIDTH_A):
    """Velocity width of a wavelength pixel at the Lyman-alpha redshift ``z``.

    Parameters
    ----------
    z : float or ndarray
        Absorber redshift.
    pixel_width_A : float, default: DESI_PIXEL_WIDTH_A
        Observed-frame pixel width in Angstrom.

    Returns
    -------
    float or ndarray
        ``c * pixel_width_A / (1 + z) / lambda_Lya`` in km/s.
    """
    return SPEED_OF_LIGHT_KMS * pixel_width_A / (1 + z) / LYA_WAVELENGTH_A
