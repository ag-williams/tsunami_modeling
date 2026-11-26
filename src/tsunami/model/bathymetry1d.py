"""Analytic bathymetry profiles for the 1-D validation cases.

Real bathymetry datasets arrive in later phases; these simple profiles
keep the Phase 1 benchmarks exactly solvable.  All profiles are static
(unchanging in time), as required by the model assumptions.
"""

from __future__ import annotations

import numpy as np


def constant_depth(x, h0):
    """Constant depth ``h(x) = h0``.

    Parameters
    ----------
    x : array_like
        Position [m] (unused, only fixes the output shape).
    h0 : float
        Water depth [m].

    Returns
    -------
    numpy.ndarray
        Depth at each node [m].
    """
    return np.full_like(np.asarray(x, dtype=float), float(h0))


def sloping_beach(x, alpha):
    """Uniform sloping bed ``h(x) = alpha x`` (shoreline at x = 0).

    Parameters
    ----------
    x : array_like
        Position [m], non-negative.
    alpha : float
        Bed slope, dimensionless (depth in m equals alpha times x in m).

    Returns
    -------
    numpy.ndarray
        Depth at each node [m].

    Raises
    ------
    ValueError
        If ``alpha <= 0`` or any position is negative.
    """
    x = np.asarray(x, dtype=float)
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if np.any(x < 0):
        raise ValueError("positions must be non-negative (x=0 is the shore)")
    return float(alpha) * x
