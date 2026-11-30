"""Scenario runner: tsunami source, absorbing layer, region run.

This module turns a :class:`~tsunami.model.bathymetry2d.Region` into a
finished simulation -- model parameters, initial conditions and boundary
conditions live here, next to the solver they drive, so the simulation
code stays independently importable and testable (project requirement).
It is region-agnostic: the Phase 3 modelled region and real bathymetry
loaded by :mod:`tsunami.model.bathymetry_raster` run through the same
entry point.

Components
----------
* :func:`seismic_source` -- the impulsive initial elevation eta(x, y, 0)
  (zero initial velocity): a zero-mean Gaussian wavelet standing in for
  an earthquake's instantaneous seafloor deformation (uplift + gentle
  subsidence ring).
* :func:`sponge_layer` -- the per-step damping profile of the approximate
  absorbing layer: zero over the interior, smoothly ramped up across the
  chosen open edges (``edges=``) so waves leave the domain instead of
  bouncing back off those walls.  Coastlines need no sponge: the land
  mask already reflects there.
* :func:`run_region` -- build the source + damping, pick a CFL time step
  and integrate the CTCS scheme, returning the saved history.
  (:func:`run_modeled_region` is kept as a backwards-compatible alias
  from Phase 3.)

Everything is plain NumPy with no plotting or I/O (the notebook draws the
results; Pyodide runs this unchanged in the browser).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bathymetry2d import Region
from .solver2d import NEUMANN, cfl_dt2d, run_ctcs2d

__all__ = [
    "DEFAULTS",
    "SPONGE_EDGES",
    "RunResult",
    "run_region",
    "run_modeled_region",
    "seismic_source",
    "sponge_layer",
]

# Default scenario parameters (SI units).  The UI of a later phase will
# expose most of these; they are collected here so the notebook, the
# tests and the eventual UI all quote the same numbers.
DEFAULTS = {
    # Initial tsunami source (zero-mean Gaussian wavelet, metres/metres).
    "amplitude": 2.0,       # peak initial elevation eta0 [m]
    "source_x": 60e3,       # source centre, offshore [m]
    "source_y": 100e3,      # source centre, alongshore [m]
    "source_sigma": 15e3,   # source radius (Gaussian sigma) [m]
    # Absorbing layer on the open edges (see SPONGE_EDGES).
    "absorb": True,
    "sponge_width": 40e3,     # width of the damping ramp [m]
    "sponge_strength": 0.15,  # max damping per step, in [0, 1)
    # Time integration.
    "cfl": 0.9,             # CFL safety factor
    "t_end": 2400.0,        # simulated duration [s] (~40 min)
    "n_frames": 75,         # approximate number of saved snapshots
}

# Which domain edges get the absorbing layer by default: the three sides
# that face open water in the Phase 3 modelled region (its coast is the
# right edge).  Regions whose coast is interior (the real datasets) can
# absorb on all four edges instead -- pass `edges=` to sponge_layer /
# run_region.
SPONGE_EDGES = ("left", "bottom", "top")


@dataclass(frozen=True, eq=False)
class RunResult:
    """Saved history of one modelled-region run.

    Attributes
    ----------
    times : numpy.ndarray, shape (n_saved,)
        Saved times [s] (``times[0] = 0``).
    eta : numpy.ndarray, shape (n_saved, ny, nx)
        Surface elevation eta(x, y, t) [m]; land rows are exactly zero.
    dt : float
        Time step used [s] (the CFL-limited step of the grid).
    cfl : float
        Requested CFL safety factor.
    n_steps : int
        Total number of time steps taken.
    region : Region
        The bathymetry / land mask the run used.
    damping : numpy.ndarray or None
        Per-step damping field chi that was applied (``None`` when the
        run was fully reflecting).  Useful to plot the sponge zone.
    """

    times: np.ndarray
    eta: np.ndarray
    dt: float
    cfl: float
    n_steps: int
    region: Region
    damping: np.ndarray | None


def seismic_source(region, x0, y0, sigma, amplitude=2.0):
    """Impulsive initial elevation: a zero-mean Gaussian wavelet.

    The seafloor deformation of an earthquake is uplift over one patch
    and subsidence over the surrounding one, so it has essentially no
    net volume.  The modelled source therefore uses the zero-integral
    Gaussian wavelet

        eta0(r) = amplitude * (1 - r^2 / (2 sigma^2)) exp(-r^2 / (2 sigma^2))

    (``r`` the distance from the source centre): a peak of ``amplitude``
    at the centre, a gentle subsidence ring of ``-0.135 amplitude``,
    and an exact integral of zero.  Besides being the more realistic
    deformation, the zero mean matters numerically: the Laplace
    operator conserves the domain average of eta and the sponge layer
    (a damping of eta_t) cannot remove it either, so a source with net
    volume would leave a permanent uniform sea-level offset behind
    after the waves have left.

    Parameters
    ----------
    region : Region
        Modelled region supplying the grid and the land mask.
    x0, y0 : float
        Centre of the source [m].
    sigma : float
        Wavelet radius [m] (``> 0``); it sets the dominant wavelength
        of the generated wave.
    amplitude : float, optional
        Peak initial elevation at the centre [m] (negative flips the
        sign of the whole wavelet).

    Returns
    -------
    numpy.ndarray, shape (ny, nx)
        eta(x, y, 0) [m], exactly zero on land.

    Raises
    ------
    ValueError
        For ``sigma <= 0`` or a source centre that falls outside the
        modelled water domain.
    """
    if sigma <= 0:
        raise ValueError("source sigma must be positive")
    X, Y = region.X, region.Y
    idx = int(np.argmin(np.abs(region.x - x0)))
    idy = int(np.argmin(np.abs(region.y - y0)))
    if not region.wet[idy, idx]:
        raise ValueError(
            f"the source centre ({x0:g}, {y0:g}) m lies outside the "
            "modelled water domain"
        )
    r2 = (X - float(x0)) ** 2 + (Y - float(y0)) ** 2
    u = r2 / (2.0 * float(sigma) ** 2)
    eta0 = float(amplitude) * (1.0 - u) * np.exp(-u)
    # Enforce the coastline exactly: land starts at elevation 0 here.
    return np.where(region.wet, eta0, 0.0)


def sponge_layer(x, y, width, strength, wet=None, edges=SPONGE_EDGES):
    """Per-step damping profile chi(x, y) of the absorbing layer.

    The damping is zero in the interior, then ramps up smoothly
    (smoothstep, so both chi and dchi/ds vanish at the inner edge -- a
    gradual ramp reflects far less than an abrupt one) across a strip of
    ``width`` at the requested domain edges.  Choose the edges that face
    open water; edges that meet a coastline need no sponge because the
    land mask already reflects there.

    Parameters
    ----------
    x, y : array_like
        1-D node coordinates [m], uniform spacing.
    width : float
        Width of the absorbing strip [m] (``> 0``).
    strength : float
        Maximum damping per time step, dimensionless in ``[0, 1)``; the
        update removes this fraction of the previous level's increment
        (a Rayleigh damping of the wave velocity).  ``0.1``--``0.2``
        absorbs long waves over a strip a few tens of km wide.
    wet : array_like of bool, shape (ny, nx), optional
        Water mask; chi is forced to zero on land so land nodes are
        untouched.
    edges : sequence of str, optional
        Which edges absorb: any of ``"left"``, ``"right"``,
        ``"bottom"``, ``"top"`` (the default: the three open sides of
        the Phase 3 modelled region, whose coast is the right edge).

    Returns
    -------
    numpy.ndarray, shape (ny, nx)
        chi in ``[0, strength]``; zero wherever ``wet`` is False.

    Raises
    ------
    ValueError
        For non-positive ``width``, a strength outside ``[0, 1)``, an
        empty/unknown ``edges`` entry, or a mask whose shape does not
        match the grid.
    """
    if width <= 0:
        raise ValueError("sponge width must be positive")
    if not 0.0 <= strength < 1.0:
        raise ValueError("sponge strength must lie in [0, 1)")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size < 2 or y.size < 2:
        raise ValueError("x and y must be 1-D arrays with at least 2 nodes")
    edges = tuple(edges)
    if not edges:
        raise ValueError("edges must name at least one domain edge")

    X, Y = np.meshgrid(x, y, indexing="xy")

    def ramp(distance):
        """Smoothstep that is 1 at the domain edge and 0 `width` inside.

        Both the value and its derivative vanish at the inner edge, so
        the damping grows gradually as a wave approaches the wall -- a
        sudden step would reflect strongly.
        """
        s = 1.0 - np.clip(distance / float(width), 0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)

    ramps = []
    for edge in edges:
        if edge == "left":
            ramps.append(ramp(X - x[0]))
        elif edge == "right":
            ramps.append(ramp(x[-1] - X))
        elif edge == "bottom":
            ramps.append(ramp(Y - y[0]))
        elif edge == "top":
            ramps.append(ramp(y[-1] - Y))
        else:
            raise ValueError(
                f"unknown sponge edge {edge!r}; expected 'left', 'right', "
                "'bottom' or 'top'"
            )
    chi = float(strength) * np.maximum.reduce(ramps)
    if wet is not None:
        wet = np.asarray(wet, dtype=bool)
        if wet.shape != chi.shape:
            raise ValueError("wet must have the same shape as grid(x, y)")
        chi = np.where(wet, chi, 0.0)
    return chi


def run_region(
    region,
    *,
    amplitude=DEFAULTS["amplitude"],
    source_x=DEFAULTS["source_x"],
    source_y=DEFAULTS["source_y"],
    source_sigma=DEFAULTS["source_sigma"],
    absorb=DEFAULTS["absorb"],
    sponge_width=DEFAULTS["sponge_width"],
    sponge_strength=DEFAULTS["sponge_strength"],
    edges=SPONGE_EDGES,
    cfl=DEFAULTS["cfl"],
    t_end=DEFAULTS["t_end"],
    save_every=None,
    on_step=None,
):
    """Run the tsunami over a region and return the history.

    Works for any :class:`~tsunami.model.bathymetry2d.Region` -- the
    Phase 3 modelled region or one loaded from real bathymetry with
    :func:`~tsunami.model.bathymetry_raster.region_from_raster`.  The
    initial condition is :func:`seismic_source`, the boundaries are the
    reflecting land mask plus the approximate absorbing layer of
    :func:`sponge_layer` on the requested open edges (unless
    ``absorb=False``, which gives a fully reflective box), and the time
    step is the 2-D CFL step at safety factor ``cfl``.

    Parameters
    ----------
    region : Region
        Bathymetry and land mask to run on.
    amplitude, source_x, source_y, source_sigma : float, optional
        Source parameters (see :func:`seismic_source`).
    absorb : bool, optional
        Apply the absorbing layer on the ``edges``.  With ``absorb=False``
        all boundaries reflect and the discrete energy is exactly
        conserved (useful for comparisons).
    sponge_width, sponge_strength : float, optional
        Absorbing-layer geometry (see :func:`sponge_layer`).
    edges : sequence of str, optional
        Which domain edges absorb (default: the three open sides of the
        modelled region).  Real regions with an interior coastline can
        absorb on all four edges.
    cfl : float, optional
        CFL safety factor in (0, 1].
    t_end : float, optional
        Simulated duration [s].
    save_every : int, optional
        Store the state every this many steps.  The default aims at
        ``DEFAULTS["n_frames"]`` snapshots (enough for a smooth
        animation without storing every step); the initial and final
        states are always stored.
    on_step : callable, optional
        ``on_step(n, eta)`` per time step (see
        :func:`tsunami.model.solver2d.run_ctcs2d`); use it to record
        probes such as a fibre-optic cable without keeping the full
        history.

    Returns
    -------
    RunResult
        Times, elevations, the step actually used and the region.

    Raises
    ------
    ValueError
        For a non-positive ``t_end``/``cfl``, a source off the water, or
        an unknown sponge edge.
    """
    if t_end <= 0:
        raise ValueError("t_end must be positive")
    if not 0.0 < cfl <= 1.0:
        raise ValueError("cfl must lie in (0, 1]")

    eta0 = seismic_source(
        region, source_x, source_y, source_sigma, amplitude
    )
    chi = (
        sponge_layer(
            region.x, region.y, sponge_width, sponge_strength,
            wet=region.wet, edges=edges,
        )
        if absorb
        else None
    )

    # CFL-limited step from the deepest water on the grid (c_max uses
    # h.max(); land is zero there and does not affect it).
    dt = cfl_dt2d(region.h, region.dx, region.dy, cfl)
    n_steps = max(1, int(round(t_end / dt)))
    if save_every is None:
        # Aim at DEFAULTS["n_frames"] snapshots, always a valid integer.
        save_every = max(1, int(round(n_steps / DEFAULTS["n_frames"])))

    times, eta = run_ctcs2d(
        region.h,
        region.dx,
        region.dy,
        dt,
        eta0,
        bc=NEUMANN,
        n_steps=n_steps,
        save_every=save_every,
        wet=region.wet,
        damping=chi,
        on_step=on_step,
    )
    return RunResult(
        times=times,
        eta=eta,
        dt=dt,
        cfl=cfl,
        n_steps=n_steps,
        region=region,
        damping=chi,
    )


# Backwards-compatible alias: Phase 3 named this entry point after the
# modelled region it was written for; `run_region` is the general name.
run_modeled_region = run_region
