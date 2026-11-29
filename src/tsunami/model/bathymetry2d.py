"""Synthetic two-dimensional bathymetry for the first modelled region.

Real bathymetry datasets (US West Coast, Alaska, Caribbean) arrive in
later phases; this module builds the simple, idealised region the Phase 3
simulator runs on: a 200 km by 200 km box holding smooth but *variable*
water depths with a very simple coastline on the right-hand (eastern)
side.

Layout and conventions
----------------------
* ``x`` runs offshore -> east (axis 1), ``y`` runs alongshore (axis 0)
  and fields have shape ``(ny, nx)`` -- the solver's convention.
* The shoreline is a single gentle swell

      x_shore(y) = x_coast + coast_wobble * sin(2 pi y / coast_wavelength)

  so land (``x > x_shore``) occupies the right-hand side of the box and
  the coastline wobbles by a few kilometres.  With the default
  parameters the coastline is *exactly* this curve -- ``wet == (X <
  x_shore)`` -- which keeps the modelled coast as simple as promised.
* Water depth increases smoothly to the west (offshore): from the
  model's minimum depth ``h_min`` at the coastline up to ``h_deep`` on
  the abyssal side, following a shelf profile that is steepest near the
  shore and flattens offshore.  Three long-wavelength sinusoids perturb
  the depth by a few hundred metres; they taper to zero at the coastline
  so the coast stays simple while the interior wave speed varies (which
  bends the wavefronts -- gentle refraction).

Land and the shallow cutoff
---------------------------
The linear long-wave model is only valid in water deeper than a shallow
cutoff (project document: "the domain stops at a minimum depth, roughly
50 to 100 m, since the linear model fails near shore").  So:

* ``elevation`` is the bed elevation z(x, y) [m, positive up, sea level
  z = 0);
* ``wet = elevation < -h_min`` is the modelled (water) domain, i.e.
  every node deeper than the cutoff;
* land (``~wet``) is excluded from the computation.  Because every face
  between a water node and a land node carries zero flux (no flow,
  d eta/dn = 0), land *is* the reflecting coastline the waves bounce
  off -- and the same mask that real bathymetry data (which ships with
  land) will use in a later phase.

Functions are plain NumPy with no plotting or I/O, so the module runs
unchanged inside the browser via Pyodide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Nominal shoreline position [m] and its alongshore wobble amplitude [m].
COAST_X = 150e3
COAST_WOBBLE = 8e3

# One gentle swell along the default 200 km coastline [m].
COAST_WAVELENGTH = 200e3

# Shape of the gentle depth undulations: wavelengths [m], phases [rad]
# and relative weights of the three long-wavelength sinusoids.  Fixed
# (not random) so the region is reproducible bit-for-bit from call to
# call.  The weights are normalised to +-1 in :func:`modeled_region`.
UNDULATION_WAVELENGTHS = (110e3, 85e3, 140e3)
UNDULATION_PHASES = (0.0, 1.1, 2.3)
UNDULATION_WEIGHTS = (1.0, 1.0, 0.6)


def shoreline(y, x_coast=COAST_X, coast_wobble=COAST_WOBBLE,
              coast_wavelength=COAST_WAVELENGTH):
    """Position of the coastline ``x_shore(y)`` [m].

    A single sinusoidal swell; land lies at ``x > x_shore(y)``.

    Parameters
    ----------
    y : array_like
        Alongshore coordinates [m].
    x_coast : float, optional
        Mean shoreline position [m] measured from the offshore edge.
    coast_wobble : float, optional
        Amplitude of the alongshore wobble [m] (``>= 0``).
    coast_wavelength : float, optional
        Alongshore wavelength of the wobble [m]; the default gives one
        full gentle swell across the default domain.

    Returns
    -------
    numpy.ndarray
        Shoreline position at each ``y`` [m], same shape as ``y``.

    Raises
    ------
    ValueError
        For non-positive wavelength or negative wobble.
    """
    if coast_wavelength <= 0:
        raise ValueError("coast_wavelength must be positive")
    if coast_wobble < 0:
        raise ValueError("coast_wobble must be non-negative")
    y = np.asarray(y, dtype=float)
    return float(x_coast) + float(coast_wobble) * np.sin(
        2.0 * np.pi * y / float(coast_wavelength)
    )


@dataclass(frozen=True, eq=False)
class Region:
    """A rectangular modelled region: grid, bathymetry and land mask.

    Attributes
    ----------
    x : numpy.ndarray, shape (nx,)
        x-coordinates [m]; x runs offshore -> east, uniformly spaced.
    y : numpy.ndarray, shape (ny,)
        y-coordinates [m]; y runs alongshore, uniformly spaced.
    h : numpy.ndarray, shape (ny, nx)
        Water depth [m]; zero on land (``wet`` False).  This is the
        ``h`` handed to the solver: land nodes are excluded by the mask,
        so ``c = sqrt(g h)`` is never evaluated there.
    wet : numpy.ndarray, shape (ny, nx), bool
        True where the node belongs to the modelled water domain.
    elevation : numpy.ndarray, shape (ny, nx)
        Bed elevation z [m], positive up (sea level is z = 0).  With
        the default construction ``wet == (elevation < -h_min)``.
    h_min : float
        Minimum modelled depth [m] (the shallow cutoff); the coastline
        is the ``z = -h_min`` contour.
    """

    x: np.ndarray
    y: np.ndarray
    h: np.ndarray
    wet: np.ndarray
    elevation: np.ndarray
    h_min: float

    @property
    def nx(self) -> int:
        """Number of nodes along x."""
        return int(self.x.size)

    @property
    def ny(self) -> int:
        """Number of nodes along y."""
        return int(self.y.size)

    @property
    def dx(self) -> float:
        """Grid spacing along x [m]."""
        return float(self.x[1] - self.x[0])

    @property
    def dy(self) -> float:
        """Grid spacing along y [m]."""
        return float(self.y[1] - self.y[0])

    @property
    def X(self) -> np.ndarray:
        """x-coordinate of every node, shape ``(ny, nx)`` [m]."""
        return np.meshgrid(self.x, self.y, indexing="xy")[0]

    @property
    def Y(self) -> np.ndarray:
        """y-coordinate of every node, shape ``(ny, nx)`` [m]."""
        return np.meshgrid(self.x, self.y, indexing="xy")[1]

    @property
    def land(self) -> np.ndarray:
        """Boolean land mask, shape ``(ny, nx)`` (``~wet``)."""
        return ~self.wet


def modeled_region(
    nx=401,
    ny=401,
    lx=200e3,
    ly=200e3,
    *,
    h_deep=4000.0,
    h_min=100.0,
    x_coast=COAST_X,
    coast_wobble=COAST_WOBBLE,
    coast_wavelength=COAST_WAVELENGTH,
    shelf_length=150e3,
    land_slope=0.01,
    undulation=450.0,
):
    """Build the simple coastal region: depth, land mask and grid.

    The bed elevation is

        z(x, y) = -h_min - (h_deep - h_min) * S(d)        [d >= 0, water]
                 -h_min + land_slope * (-d)              [d < 0, land]
                 + undulation * taper(d) * mix(x, y)      [water only]

    where ``d = x_shore(y) - x`` is the distance offshore of the
    (wavy) shoreline, ``S(d) = 1 - (1 - u)^2`` with ``u = clip(d /
    shelf_length, 0, 1)`` is a shelf profile that is steepest at the
    coast and flattens offshore, ``taper`` is a smoothstep that vanishes
    at the coastline (so the coast stays simple) and ``mix`` is a sum of
    three long-wavelength sinusoids of order unity (so the interior is
    smooth but variable).

    With the defaults the perturbation can never overcome the shelf
    depth (``2 (h_deep - h_min) > 6 * undulation``), so the water domain
    is exactly ``{x < x_shore(y)}``.

    Parameters
    ----------
    nx, ny : int, optional
        Number of nodes along x and y (``>= 3`` each).
    lx, ly : float, optional
        Domain size along x and y [m] (``> 0``).
    h_deep : float, optional
        Offshore (deepest) depth [m] (``> h_min``).
    h_min : float, optional
        Minimum modelled depth at the coastline [m] (``> 0``) -- the
        shallow cutoff of the linear model.
    x_coast, coast_wobble, coast_wavelength : float, optional
        Coastline geometry [m] (see :func:`shoreline`).  The coastline
        must stay inside the domain.
    shelf_length : float, optional
        Offshore distance over which the shelf deepens [m] (``> 0``).
    land_slope : float, optional
        Rise of the bed on the land side, dimensionless (depth in m per
        metre of landward distance; ``> 0``).
    undulation : float, optional
        Peak amplitude of the smooth depth undulations [m] (``>= 0``).

    Returns
    -------
    Region
        Grid, depth, land mask and bed elevation (see :class:`Region`).

    Raises
    ------
    ValueError
        For out-of-range sizes, depths, geometry or undulation.

    Notes
    -----
    The undulation is built from the module constants
    :data:`UNDULATION_WAVELENGTHS`, :data:`UNDULATION_PHASES` and
    :data:`UNDULATION_WEIGHTS`, so repeated calls return identical
    fields.  All arrays are static (the seabed is rigid), as assumed by
    the model.
    """
    if int(nx) < 3 or int(ny) < 3:
        raise ValueError("nx and ny must both be at least 3")
    if lx <= 0 or ly <= 0:
        raise ValueError("lx and ly must be positive")
    if h_min <= 0:
        raise ValueError("h_min must be positive")
    if h_deep <= h_min:
        raise ValueError("h_deep must be greater than h_min")
    if shelf_length <= 0:
        raise ValueError("shelf_length must be positive")
    if land_slope <= 0:
        raise ValueError("land_slope must be positive")
    if undulation < 0:
        raise ValueError("undulation must be non-negative")
    if coast_wavelength <= 0:
        raise ValueError("coast_wavelength must be positive")
    if coast_wobble < 0:
        raise ValueError("coast_wobble must be non-negative")
    if not (0.0 <= x_coast - coast_wobble
            and x_coast + coast_wobble <= lx):
        raise ValueError(
            "the coastline (x_coast +- coast_wobble) must lie inside "
            "the domain (0, lx)"
        )

    # Uniform node coordinates; x increases eastwards (offshore -> land)
    # and y increases northwards.  Fields come out shaped (ny, nx).
    x = np.linspace(0.0, float(lx), int(nx))
    y = np.linspace(0.0, float(ly), int(ny))
    X, Y = np.meshgrid(x, y, indexing="xy")

    # Signed distance offshore of the shoreline: d > 0 in water.
    x_shore = shoreline(Y, x_coast, coast_wobble, coast_wavelength)
    d = x_shore - X

    # Shelf profile: u = 0 at the coastline, 1 one shelf_length offshore
    # (and beyond), so the shelf steepens near the coast and flattens
    # offshore.  S = 1 - (1 - u)^2 matches depth = h_min at the coast.
    u = np.clip(d / float(shelf_length), 0.0, 1.0)
    shelf = 1.0 - (1.0 - u) ** 2
    elevation = np.where(
        d >= 0.0,
        -float(h_min) - (float(h_deep) - float(h_min)) * shelf,
        -float(h_min) + float(land_slope) * (-d),
    )

    # Gentle, long-wavelength depth perturbation (the "variable" part),
    # tapered to zero at the coastline so the coast remains simple.
    if undulation > 0.0:
        taper = 3.0 * u**2 - 2.0 * u**3          # smoothstep, 0 at u = 0
        l1, l2, l3 = UNDULATION_WAVELENGTHS
        p1, p2, p3 = UNDULATION_PHASES
        w1, w2, w3 = UNDULATION_WEIGHTS
        mix = (
            w1 * np.sin(2.0 * np.pi * X / l1 + p1)
            * np.cos(2.0 * np.pi * Y / l2 + p2)
            + w3 * np.sin(2.0 * np.pi * Y / l3 + p3)
        ) / (w1 + w3)
        elevation = elevation + float(undulation) * taper * mix

    # Modelled water = deeper than the shallow cutoff; land is excluded.
    wet = elevation < -float(h_min)
    h = np.where(wet, -elevation, 0.0)

    return Region(
        x=x,
        y=y,
        h=h,
        wet=wet,
        elevation=elevation,
        h_min=float(h_min),
    )
