"""
Internal (intramolecular) motion supplied by the user: SHADE3 (Madsen & Hoser 2014).

Two kinds of input are read from the CIF (see cifio.structure_from_block):

* internal MSDs of individual H atoms along the SHADE local frame (bond direction,
  out-of-plane, in-plane), in Å² or as harmonic frequencies in cm^-1 -- these replace
  the library values for those H atoms;
* full internal U tensors for (ideally) every atom, e.g. from a periodic DFT frequency
  calculation -- subtracted from the non-H ADPs before the TLS fit, and added to the
  TLS (or riding) part for the H atoms.

This module holds the physics shared with the CRYSTAL converter.
"""

import math

# CODATA 2018
HBAR = 1.054571817e-34          # J s
KB = 1.380649e-23               # J / K
C_CM = 2.99792458e10            # speed of light, cm / s
AMU = 1.66053906660e-27         # kg

# h / (8 pi^2 c amu) in Å² cm^-1: <u²> of a 1 amu oscillator of 1 cm^-1 at T = 0
_ZERO_POINT = HBAR / (2.0 * 2.0 * math.pi * C_CM * AMU) * 1e20
_CM_TO_K = 2.0 * math.pi * HBAR * C_CM / KB      # hc/k: cm^-1 -> K  (1.4388 K cm)


def harmonic_msd(nu_cm: float, temperature: float, reduced_mass: float = 1.0) -> float:
    """
    Mean-square displacement (Å²) of a harmonic oscillator of wavenumber nu_cm (cm^-1)
    and reduced mass (amu) at temperature T (K):

        <u²> = h / (8 pi² c mu nu) * coth(h c nu / 2 k T)

    With mu = 1 amu this is the SHADE3 server's conversion of user-supplied frequencies
    (which used the rounded constants 33.69 and 0.695; difference < 0.1 %).
    """
    if nu_cm <= 0:
        raise ValueError('frequency must be positive')
    x = _CM_TO_K * nu_cm / (2.0 * temperature) if temperature > 0 else math.inf
    coth = 1.0 if x > 350 else 1.0 / math.tanh(x)
    return _ZERO_POINT / (reduced_mass * nu_cm) * coth
