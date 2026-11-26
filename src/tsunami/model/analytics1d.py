"""Analytical solutions used to validate the 1-D solver.

Each function returns the exact surface elevation ``eta(x, t)`` [m] for a
benchmark configuration.  They are deliberately written as pure
functions of ``x`` and ``t`` so that they can be evaluated on the same
grid as a numerical run and compared directly.

Benchmarks
----------
``standing_wave``
    Closed basin of constant depth with reflective (Neumann) walls.
    Eigenmode ``eta = A cos(k x) cos(omega t)`` with ``k = n pi / L``
    and ``omega = c k``, ``c = sqrt(g h0)``.  Starts at rest, so it
    matches the document's impulsive-source assumption exactly.

``traveling_gaussian``
    Constant-depth right-moving pulse (d'Alembert solution
    ``eta = F(x - c t)``), optionally wrapped periodically.

``sloping_beach_mode``
    Uniform sloping beach ``h = alpha x`` (shore at x = 0, deep wall at
    x = L).  The linear long-wave equation with this bathymetry has
    exact eigenmodes ``eta = J_0(j_{1,n} sqrt(x/L)) cos(omega t)`` with
    ``omega_n = (j_{1,n}/2) sqrt(g alpha / L)``, where ``j_{1,n}`` is
    the n-th zero of the Bessel function J_1.  The J_1 zero is exactly
    the zero-flux (Neumann) condition at the deep wall, and the mode is
    regular at the shoreline where h = 0.  Its amplitude envelope grows
    shoreward like ``x^{-1/4}`` -- the shoaling effect the model must
    reproduce.
"""

from __future__ import annotations

import numpy as np
from scipy import special

from .solver1d import GRAVITY


def standing_wave(x, t, h0, L, mode=1, amplitude=1.0):
    """Exact standing wave in a closed basin of constant depth.

    Parameters
    ----------
    x : array_like
        Position [m], in ``[0, L]``.
    t : float or array_like
        Time(s) [s].
    h0 : float
        Constant water depth [m].
    L : float
        Basin length [m] (walls at x = 0 and x = L).
    mode : int, optional
        Eigenmode number n >= 1 (n half-wavelengths fit in L).
    amplitude : float, optional
        Surface elevation amplitude A [m] at t = 0 (mode maximum).

    Returns
    -------
    numpy.ndarray
        Exact surface elevation eta(x, t) [m].
    """
    x = np.asarray(x, dtype=float)
    c = np.sqrt(GRAVITY * h0)
    k = mode * np.pi / L
    omega = c * k
    return amplitude * np.cos(k * x) * np.cos(omega * t)


def traveling_gaussian(x, t, h0, x0, sigma, amplitude=1.0, period=None):
    """Exact right-moving Gaussian pulse (d'Alembert solution).

    Parameters
    ----------
    x : array_like
        Position [m].
    t : float or array_like
        Time(s) [s].
    h0 : float
        Constant water depth [m]; the pulse travels at ``c = sqrt(g h0)``.
    x0 : float
        Initial pulse centre [m].
    sigma : float
        Gaussian standard deviation [m].
    amplitude : float, optional
        Peak amplitude A [m].
    period : float, optional
        If given, the displacement is wrapped into ``[-period/2,
        period/2)`` so the solution matches a periodic domain.

    Returns
    -------
    numpy.ndarray
        Exact surface elevation eta(x, t) [m].
    """
    x = np.asarray(x, dtype=float)
    c = np.sqrt(GRAVITY * h0)
    disp = x - x0 - c * np.asarray(t, dtype=float)
    if period is not None:
        disp = (disp + 0.5 * period) % period - 0.5 * period
    return amplitude * np.exp(-0.5 * (disp / sigma) ** 2)


def sloping_beach_mode(x, t, alpha, L, mode=1, amplitude=1.0):
    """Exact eigenmode on a uniform sloping beach ``h = alpha x``.

    Solves ``d/dx ( g alpha x d eta/dx ) = -omega^2 eta`` with zero flux
    at the deep wall (x = L) and regularity at the shoreline (x = 0,
    where h = 0):

        eta(x, t) = A J_0( j_{1,n} sqrt(x/L) ) cos(omega_n t),
        omega_n   = (j_{1,n} / 2) sqrt(g alpha / L),

    with ``j_{1,n}`` the n-th zero of J_1 (the condition
    ``J_1(j_{1,n}) = 0`` is ``d eta/dx = 0`` at x = L).

    Parameters
    ----------
    x : array_like
        Position [m], in ``[0, L]`` (x = 0 is the shoreline).
    t : float or array_like
        Time(s) [s].
    alpha : float
        Bed slope, dimensionless (``h = alpha x``).
    L : float
        Domain length [m]; the depth at the deep wall is ``alpha L``.
    mode : int, optional
        Eigenmode number n >= 1.
    amplitude : float, optional
        Surface elevation amplitude A [m] at the shoreline (x = 0) at
        t = 0.

    Returns
    -------
    numpy.ndarray
        Exact surface elevation eta(x, t) [m].

    Raises
    ------
    ValueError
        If ``mode < 1`` or ``alpha <= 0``.
    """
    x = np.asarray(x, dtype=float)
    if mode < 1:
        raise ValueError("mode must be >= 1")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    j1n = special.jn_zeros(1, mode)[mode - 1]
    omega = 0.5 * j1n * np.sqrt(GRAVITY * alpha / L)
    z = j1n * np.sqrt(x / L)
    return amplitude * special.jv(0, z) * np.cos(omega * t)


def sloping_beach_period(alpha, L, mode=1):
    """Period [s] of the ``mode``-th sloping-beach eigenmode."""
    j1n = special.jn_zeros(1, mode)[mode - 1]
    omega = 0.5 * j1n * np.sqrt(GRAVITY * alpha / L)
    return 2.0 * np.pi / omega
