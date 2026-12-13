"""Published heat transfer and friction correlations (theory manual §3.10).

Each function is plain algebra on arrays, written so that it also accepts
complex numbers: ``with_derivatives`` differentiates them by the complex step,
which is exact to rounding.  Branches are chosen on the real part.
"""

from __future__ import annotations

import numpy as np

LAMINAR, TURBULENT = 2300.0, 4000.0     # Reynolds numbers the transition is taken between


def with_derivatives(f, *args):
    """``f(*args)`` and its derivative with respect to each argument, for an
    elementwise ``f`` of arrays of one shape."""
    args = [np.asarray(a, float) for a in args]
    step = 1e-30
    return f(*args), [np.imag(f(*[a + 1j * step if i == k else a for i, a in enumerate(args)])) / step
                      for k in range(len(args))]


def _transition(Re, laminar, turbulent):
    """``laminar(Re)`` below 2300, ``turbulent(Re)`` above 4000, and linear in
    Re between their values at the two ends (Gnielinski 2013)."""
    x = np.clip((Re.real - LAMINAR) / (TURBULENT - LAMINAR), 0.0, 1.0)
    t = np.where((x > 0) & (x < 1), (Re - LAMINAR) / (TURBULENT - LAMINAR), x)
    lo = laminar(np.where(x > 0, LAMINAR, Re))
    hi = turbulent(np.where(x < 1, TURBULENT, Re))
    return (1.0 - t) * lo + t * hi


def petukhov_friction(Re):
    """Darcy friction factor of fully developed turbulent flow in a smooth
    pipe (Petukhov 1970), 3000 < Re < 5e6."""
    return (0.790 * np.log(Re) - 1.64) ** -2


def darcy_friction(Re):
    """Darcy friction factor in a smooth pipe: 64/Re, or ``petukhov_friction``."""
    Re = np.asarray(Re)
    return _transition(Re, lambda r: 64.0 / r, petukhov_friction)


def nusselt(Re, Pr: float):
    """Nusselt number of fully developed flow in a smooth pipe: 48/11 for
    laminar flow at constant heat flux, Gnielinski (1976) for turbulent flow,
    3000 < Re < 5e6 and 0.5 < Pr < 2000."""
    def gnielinski(r):
        f8 = petukhov_friction(r) / 8.0
        return f8 * (r - 1000.0) * Pr / (1.0 + 12.7 * np.sqrt(f8) * (Pr ** (2.0 / 3.0) - 1.0))
    Re = np.asarray(Re)
    return _transition(Re, lambda r: 48.0 / 11.0 + 0.0 * r, gnielinski)
