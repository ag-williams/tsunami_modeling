"""Analytical solutions used to validate the 2-D solver.

Only one clean closed form exists for the 2-D linear long-wave equation
under the project document's assumptions: the standing-wave eigenmode of
a rectangular basin of *constant* depth.  (With variable bathymetry the
2-D equation is not separable, so there is no analogous exact solution;
variable-depth verification is done by reduction to the 1-D solver in
the test suite instead.)
"""

from __future__ import annotations

import numpy as np

from .solver1d import GRAVITY


def standing_wave_2d(x, y, t, h0, Lx, Ly, mode_x=1, mode_y=1, amplitude=1.0):
    """Exact standing wave in a rectangular basin of constant depth.

    Eigenmode of the 2-D wave equation with Neumann walls on all four
    sides (x = 0, Lx and y = 0, Ly):

        eta(x, y, t) = A cos(k_x x) cos(k_y y) cos(omega t),
        k_x = mode_x pi / Lx,  k_y = mode_y pi / Ly,
        omega = c sqrt(k_x^2 + k_y^2),  c = sqrt(g h0).

    Starts at rest (eta_t = 0), matching the document's impulsive-source
    assumption.

    Parameters
    ----------
    x : array_like, shape (nx,)
        Positions along x [m], in ``[0, Lx]``.
    y : array_like, shape (ny,)
        Positions along y [m], in ``[0, Ly]``.
    t : float
        Time [s].
    h0 : float
        Constant water depth [m].
    Lx, Ly : float
        Basin extents [m] (walls at the domain edges).
    mode_x, mode_y : int, optional
        Eigenmode numbers >= 1 along x and y.
    amplitude : float, optional
        Surface elevation amplitude A [m] at t = 0 (mode maximum).

    Returns
    -------
    numpy.ndarray, shape (ny, nx)
        Exact surface elevation eta(x, y, t) [m], with y along axis 0
        and x along axis 1 (``meshgrid(..., indexing="xy")`` layout).

    Raises
    ------
    ValueError
        If either mode is < 1.
    """
    if mode_x < 1 or mode_y < 1:
        raise ValueError("mode_x and mode_y must be >= 1")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    c = np.sqrt(GRAVITY * h0)
    kx = mode_x * np.pi / Lx
    ky = mode_y * np.pi / Ly
    omega = c * np.hypot(kx, ky)
    # Broadcasting: cos(kx x) is a row (x along axis 1), cos(ky y) a
    # column (y along axis 0) -- the (ny, nx) field layout.
    return (
        amplitude
        * np.cos(ky * y)[:, None]
        * np.cos(kx * x)[None, :]
        * np.cos(omega * t)
    )


def standing_wave_2d_period(h0, Lx, Ly, mode_x=1, mode_y=1):
    """Period [s] of the 2-D standing-wave eigenmode."""
    c = np.sqrt(GRAVITY * h0)
    kx = mode_x * np.pi / Lx
    ky = mode_y * np.pi / Ly
    return 2.0 * np.pi / (c * np.hypot(kx, ky))
