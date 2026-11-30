"""Instrument data collection: fibre-optic cable strain and DAS spectra.

This is the Phase 5 "instrument" layer: it turns the simulated sea
surface height anomaly (SSHA) into what a submarine fibre-optic cable
would record, and provides the two standard DAS views of that record.

* :class:`Cable` / :func:`straight_cable` -- a cable as a straight line
  of grid nodes (a submarine cable cannot cross land, so land nodes are
  dropped; the sample spacing must be uniform for the f-k analysis).
* :func:`propagation_angle` -- ``theta(u)``: the signed angle between the
  tsunami's propagation direction (taken as radial from the source) and
  the cable axis.  The cable's strain sensitivity scales with
  ``cos^2(theta)``, so a wave travelling along the cable is felt strongly
  and one crossing it perpendicularly is not.
* :func:`strain_from_ssh` -- the total longitudinal strain on the cable
  from the SSHA (project equation for Phase 5)::

      eps_x = rho g dh / cosh(k h)
              * [ cos^2(theta) / (2 (lambda + mu)) + 2 (1 - 2 nu) / E ]

  with ``rho`` seawater density, ``g`` gravity, ``dh`` SSHA, ``k`` the
  tsunami wavenumber, ``h`` water depth, ``theta`` the angle above, and
  ``lambda, mu, nu, E`` the elastic moduli (seafloor Lamé moduli and the
  effective cable-assembly Poisson ratio / Young's modulus).  All
  constants are explicit keyword arguments with the Phase 5 defaults.
* :func:`cable_trace` -- run a region scenario while recording the SSHA
  at the cable nodes *every* time step (via the solver's ``on_step``
  hook), so dense time sampling costs only ``(n_steps, n_cable)``
  memory instead of a full history.
* :func:`cable_segment` -- cut an analysis window out of a cable: any
  start position and any width (default :data:`SEGMENT_LENGTH` = 38.3
  km).  Because a record is collected once for the whole cable, sliding
  or resizing the window is just a slice -- no re-running.
* :func:`resample_trace` -- resample a record onto a uniform arclength
  grid (obliquely drawn cables snap to a non-uniform staircase of grid
  nodes; the f-k transform needs uniform samples).
* :func:`fk_spectrum` -- frequency-wavenumber spectrum of a cable trace
  (the cable-wide DAS view).
* :func:`spectrogram` -- short-time Fourier transform at one cable point
  (the point-selection DAS view).
* :func:`travel_time` -- geometric long-wave travel time along a straight
  path (arrival markers).

Everything is plain NumPy/SciPy with SI units and no plotting, like the
rest of the modelling code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as _signal

from .bathymetry2d import Region
from .scenario import DEFAULTS, RunResult, run_region
from .solver2d import GRAVITY, cfl_dt2d

__all__ = [
    "Cable",
    "CableTrace",
    "SEAWATER_DENSITY",
    "LAME_LAMBDA",
    "LAME_MU",
    "POISSON_RATIO",
    "YOUNGS_MODULUS",
    "SEGMENT_LENGTH",
    "cable_segment",
    "cable_trace",
    "fk_spectrum",
    "propagation_angle",
    "resample_trace",
    "seismic_strain_k",
    "spectrogram",
    "strain_from_ssh",
    "straight_cable",
    "travel_time",
]

# ---------------------------------------------------------------------------
# Phase 5 physical constants (SI).  All strain-formula inputs are also
# explicit arguments; these are just the documented defaults.
# ---------------------------------------------------------------------------
SEAWATER_DENSITY = 1025.0    # rho [kg/m^3]
LAME_LAMBDA = 4.0e9          # lambda: seafloor Lamé modulus [Pa]
LAME_MU = 2.0e9              # mu: seafloor shear modulus [Pa]
POISSON_RATIO = 0.23         # nu: cable assembly, effective [-]
YOUNGS_MODULUS = 25.0e9      # E: cable assembly, effective [Pa]

# Default width of a cable analysis window [m].  A short window keeps the
# wave speed and the crossing angle nearly constant inside it (a clean
# f-k point); its wavenumber resolution is the aperture limit
# Delta k = 2 pi / length.  Any width can be chosen per analysis.
SEGMENT_LENGTH = 38.3e3


def seismic_strain_k(sigma):
    """Dominant wavenumber [rad/m] of the seismic_source wavelet.

    The zero-mean Gaussian wavelet of :func:`seismic_source` has a
    wavenumber spectrum ``proportional to k^2 exp(-sigma^2 k^2 / 2)``,
    peaking at ``k = sqrt(2) / sigma``.  This is the ``k`` to feed
    :func:`strain_from_ssh` for a source of radius ``sigma``.

    Parameters
    ----------
    sigma : float
        Source radius [m] (``> 0``).

    Returns
    -------
    float
        Dominant wavenumber [rad/m].
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return float(np.sqrt(2.0) / float(sigma))


@dataclass(frozen=True, eq=False)
class Cable:
    """A fibre-optic cable as an ordered chain of grid nodes.

    Attributes
    ----------
    rows, cols : numpy.ndarray, shape (nu,), int
        Grid indices of the cable nodes (into a ``Region``'s fields).
    x, y : numpy.ndarray, shape (nu,)
        Node positions [m].
    u : numpy.ndarray, shape (nu,)
        Distance along the cable [m], ``u[0] = 0``, increasing.
    h : numpy.ndarray, shape (nu,)
        Water depth at the nodes [m].
    tangent : (float, float)
        Unit vector along the cable (start -> end).
    index : numpy.ndarray, shape (nu,), int
        Positions of these nodes in the *parent* cable (an arange for a
        root cable).  Use it to cut the same nodes out of a collected
        record: ``trace.ssh[:, cable.index]``.  This is what lets any
        window of a cable be analysed without re-running the model.
    """

    rows: np.ndarray
    cols: np.ndarray
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    h: np.ndarray
    tangent: tuple
    index: np.ndarray

    @property
    def n(self) -> int:
        """Number of cable nodes."""
        return int(self.u.size)

    @property
    def du(self) -> float:
        """Mean node spacing along the cable [m]."""
        return float(np.mean(np.diff(self.u)))

    @property
    def is_uniform(self) -> bool:
        """True if the node spacing along the cable is uniform."""
        if self.n < 3:
            return True
        steps = np.diff(self.u)
        return bool(np.allclose(steps, steps[0], rtol=1e-6, atol=1e-9))


def straight_cable(region, start, end):
    """Lay a straight cable from ``start`` to ``end`` across a region.

    The line is snapped to grid nodes (exactly, for grid-aligned
    cables); land nodes are dropped, since a submarine cable cannot
    cross land.  For an oblique line the route is the nearest-node
    staircase -- its ``u`` spacing is then non-uniform and
    :func:`fk_spectrum` will refuse it (resample or use a grid-aligned
    cable for f-k work).

    Parameters
    ----------
    region : Region
        Grid to lay the cable on.
    start, end : (float, float)
        Endpoints ``(x, y)`` [m].

    Returns
    -------
    Cable
        The cable nodes, arclength, depths and tangent.

    Raises
    ------
    ValueError
        For coincident endpoints or a route with fewer than two water
        nodes.
    """
    x0, y0 = map(float, start)
    x1, y1 = map(float, end)
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length == 0.0:
        raise ValueError("cable endpoints must differ")

    # Walk the line in half-cell steps and snap each stop to its nearest
    # grid node; the walk order keeps the nodes ordered along the line.
    step = 0.5 * min(region.dx, region.dy)
    n_walk = max(2, int(np.ceil(length / step)) + 1)
    xs = np.linspace(x0, x1, n_walk)
    ys = np.linspace(y0, y1, n_walk)
    cols = np.rint((xs - region.x[0]) / region.dx).astype(int)
    rows = np.rint((ys - region.y[0]) / region.dy).astype(int)
    inside = ((rows >= 0) & (rows < region.ny)
              & (cols >= 0) & (cols < region.nx))
    rows, cols = rows[inside], cols[inside]

    # Drop repeated nodes (the walk can revisit one) and land nodes.
    if rows.size:
        first = np.ones(rows.size, dtype=bool)
        first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
        rows, cols = rows[first], cols[first]
        wet = region.wet[rows, cols]
        rows, cols = rows[wet], cols[wet]
    if rows.size < 2:
        raise ValueError("the route contains fewer than two water nodes")

    x = region.x[cols]
    y = region.y[rows]
    u = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    tangent = ((x1 - x0) / length, (y1 - y0) / length)
    n = rows.size
    return Cable(rows=rows, cols=cols, x=x, y=y, u=u,
                 h=region.h[rows, cols], tangent=tangent,
                 index=np.arange(n))


def cable_segment(cable, u0, length=SEGMENT_LENGTH):
    """Cut an analysis window out of a cable.

    The window runs along the cable from ``u0`` for ``length`` metres and
    keeps the nodes inside it (``u0 <= u <= u0 + length``).  Both the
    start and the width are free parameters -- the UI of a later phase
    can expose them as two sliders.  The returned cable carries its
    nodes' ``index`` into the parent, so a record already collected on
    the parent (see :func:`cable_trace`) is sliced with
    ``record[:, segment.index]``: no re-running, any window, any width.

    Parameters
    ----------
    cable : Cable
        Parent cable (e.g. from :func:`straight_cable`).
    u0 : float
        Start of the window along the parent cable [m].
    length : float, optional
        Window width [m] (default :data:`SEGMENT_LENGTH` = 38.3 km).
        The wavenumber resolution of an f-k spectrum of the window is
        the aperture limit ``2 pi / length``.

    Returns
    -------
    Cable
        The sub-cable: same geometry as the parent's nodes in the
        window, parent positions in ``index``.

    Raises
    ------
    ValueError
        For a non-positive width, a window that does not fit inside the
        cable, or a window spanning fewer than two nodes.
    """
    if length <= 0:
        raise ValueError("length must be positive")
    u0 = float(u0)
    tol = 1e-9 * max(1.0, float(cable.u[-1]))
    if u0 < cable.u[0] - tol or u0 + length > cable.u[-1] + tol:
        raise ValueError(
            f"the window [{u0:g}, {u0 + length:g}] m does not fit inside "
            f"the cable [0, {cable.u[-1]:g}] m"
        )
    i0 = int(np.searchsorted(cable.u, u0, side="left"))
    i1 = int(np.searchsorted(cable.u, u0 + length, side="right"))
    if i1 - i0 < 2:
        raise ValueError("the window spans fewer than two cable nodes; "
                         "increase length")
    sl = slice(i0, i1)
    return Cable(rows=cable.rows[sl], cols=cable.cols[sl],
                 x=cable.x[sl], y=cable.y[sl], u=cable.u[sl],
                 h=cable.h[sl], tangent=cable.tangent,
                 index=np.asarray(cable.index)[sl])


def resample_trace(signal, u, *, n=None, du=None):
    """Resample a cable record onto a uniform arclength grid.

    A cable drawn freely across a region snaps to a staircase of grid
    nodes whose arclength spacing is *not* uniform (oblique lines
    alternate between x- and y-steps), but
    :func:`fk_spectrum` -- a Fourier transform along the cable -- needs
    uniform samples.  This interpolates any such record onto ``n``
    uniformly spaced points spanning ``[u[0], u[-1]]``, which is exactly
    what the f-k analysis wants; :func:`spectrogram` at a single point
    needs no resampling.

    Parameters
    ----------
    signal : array_like, shape (..., nu)
        Record sampled at the cable nodes (e.g. strain or SSHA of shape
        ``(nt, nu)``).  The *last* axis is the cable axis and is the one
        resampled; leading axes pass through unchanged.
    u : array_like, shape (nu,)
        Node arclength [m], strictly increasing.
    n : int, optional
        Number of uniform samples (``>= 2``).  Default: ``nu`` (the
        sample count is preserved).
    du : float, optional
        Uniform spacing [m] (``> 0``) -- an alternative to ``n``; the
        resulting ``n`` is ``round((u[-1] - u[0]) / du) + 1`` and the
        realised spacing is ``linspace``-uniform, i.e. within one sample
        of ``du``.  Pass at most one of ``n`` and ``du``.

    Returns
    -------
    signal_out : numpy.ndarray, shape (..., n)
        The record interpolated (linearly) onto the uniform grid; same
        dtype-``float`` treatment as ``np.interp``.
    u_out : numpy.ndarray, shape (n,)
        The uniform arclength grid [m], exactly evenly spaced -- feed
        ``u_out[1] - u_out[0]`` to :func:`fk_spectrum` as ``du``.

    Raises
    ------
    ValueError
        For a non-1-D ``u``, fewer than two samples, a non-increasing
        ``u``, a last axis that does not match ``u``, ``n < 2``,
        ``du <= 0``, or passing both ``n`` and ``du``.
    """
    if n is not None and du is not None:
        raise ValueError("pass at most one of n and du")
    s = np.asarray(signal, dtype=float)
    u = np.asarray(u, dtype=float)
    if u.ndim != 1 or u.size < 2:
        raise ValueError("u must be a 1-D array with at least two samples")
    if not np.all(np.diff(u) > 0):
        raise ValueError("u must be strictly increasing")
    if s.ndim < 1 or s.shape[-1] != u.size:
        raise ValueError("the last axis of signal must match u")

    if du is not None:
        if du <= 0:
            raise ValueError("du must be positive")
        n = max(2, int(round((u[-1] - u[0]) / float(du))) + 1)
    elif n is None:
        n = int(u.size)
    if int(n) < 2:
        raise ValueError("n must be at least 2")
    n = int(n)

    u_out = np.linspace(u[0], u[-1], n)
    # np.interp works 1-D at a time: fold the leading axes away, resample
    # each row (e.g. each time sample of an (nt, nu) record), fold back.
    leading = s.shape[:-1]
    rows = s.reshape(-1, s.shape[-1])
    out = np.empty((rows.shape[0], n), dtype=float)
    for i in range(rows.shape[0]):
        out[i] = np.interp(u_out, u, rows[i])
    return out.reshape(leading + (n,)), u_out


def propagation_angle(cable, source_xy):
    """Angle theta(u) [rad] between wave direction and the cable axis.

    The tsunami's propagation direction is taken as *radial from the
    source* (the direction the direct wave travels); theta is the signed
    angle from the cable tangent to that direction, in ``(-pi, pi]``.
    Only ``cos^2(theta)`` enters the strain, but the sign of
    ``cos(theta)`` tells which way along the cable the wave runs -- used
    to overlay the expected f-k locus.

    Parameters
    ----------
    cable : Cable
        The cable.
    source_xy : (float, float)
        Source position ``(x, y)`` [m].

    Returns
    -------
    numpy.ndarray, shape (nu,)
        theta at each cable node [rad].

    Raises
    ------
    ValueError
        If a cable node coincides with the source.
    """
    sx, sy = map(float, source_xy)
    rx = cable.x - sx
    ry = cable.y - sy
    r = np.hypot(rx, ry)
    if np.any(r == 0.0):
        raise ValueError("a cable node coincides with the source")
    ux, uy = rx / r, ry / r
    tx, ty = cable.tangent
    dot = ux * tx + uy * ty
    cross = tx * uy - ty * ux
    return np.arctan2(cross, dot)


def strain_from_ssh(ssh, h, theta, k, *, rho=SEAWATER_DENSITY,
                    lmbda=LAME_LAMBDA, mu=LAME_MU,
                    poisson=POISSON_RATIO, youngs=YOUNGS_MODULUS):
    """Total longitudinal cable strain from the sea surface anomaly.

    Implements the project equation::

        eps_x = rho g dh / cosh(k h)
                * [ cos^2(theta) / (2 (lambda + mu)) + 2 (1 - 2 nu) / E ]

    The first bracket term is the seafloor-strain coupling (strongest
    when the wave runs along the cable), the second is the pressure/
    assembly term (isotropic in theta).  Everything broadcasts: e.g.
    ``ssh`` of shape (nt, nu) with ``h``/``theta`` of shape (nu,) gives
    strain of shape (nt, nu).

    Parameters
    ----------
    ssh : array_like
        Sea surface height anomaly dh [m] (the simulated eta).
    h : array_like
        Water depth at the same locations [m] (``>= 0``).
    theta : array_like
        Angle between wave direction and cable axis [rad].
    k : array_like
        Tsunami wavenumber [rad/m] (``>= 0``) -- use
        :func:`seismic_strain_k` for the source's dominant value.
    rho : float, optional
        Seawater density [kg/m^3] (``> 0``).
    lmbda, mu : float, optional
        Seafloor Lamé moduli [Pa] (``lambda + mu > 0``).
    poisson : float, optional
        Effective Poisson ratio of the cable assembly [-].
    youngs : float, optional
        Effective Young's modulus of the cable assembly [Pa] (``> 0``).

    Returns
    -------
    numpy.ndarray
        Longitudinal strain eps_x [dimensionless], broadcast shape of
        the inputs.

    Raises
    ------
    ValueError
        For non-positive ``rho``/``youngs``, ``lambda + mu <= 0``,
        negative ``k``, or negative depth.
    """
    if rho <= 0:
        raise ValueError("rho must be positive")
    if youngs <= 0:
        raise ValueError("youngs must be positive")
    if lmbda + mu <= 0:
        raise ValueError("lmbda + mu must be positive")
    ssh = np.asarray(ssh, dtype=float)
    h = np.asarray(h, dtype=float)
    theta = np.asarray(theta, dtype=float)
    k = np.asarray(k, dtype=float)
    if np.any(k < 0):
        raise ValueError("k must be non-negative")
    if np.any(h < 0):
        raise ValueError("depth must be non-negative")

    pressure = rho * GRAVITY * ssh / np.cosh(k * h)
    bracket = (np.cos(theta) ** 2 / (2.0 * (lmbda + mu))
               + 2.0 * (1.0 - 2.0 * poisson) / youngs)
    return pressure * bracket


@dataclass(frozen=True, eq=False)
class CableTrace:
    """The recorded response of a cable during one run.

    Attributes
    ----------
    times : numpy.ndarray, shape (nt,)
        Sample times [s], every time step from 0 to ``n_steps``.
    ssh : numpy.ndarray, shape (nt, nu)
        Sea surface height anomaly at the cable nodes [m].
    cable : Cable
        The cable that was recorded.
    run : RunResult
        The underlying run (its 2-D history only contains the states
        selected by ``save_every``).
    """

    times: np.ndarray
    ssh: np.ndarray
    cable: Cable
    run: RunResult


def cable_trace(region, cable, **run_kwargs):
    """Run a region scenario and record the SSHA along a cable.

    Uses the solver's ``on_step`` hook to sample ``eta`` at the cable
    nodes every time step, so the trace has full time resolution while
    the 2-D history stays small (by default only the first and last
    fields are kept -- pass ``save_every`` to keep more).

    Parameters
    ----------
    region : Region
        Region to simulate (see :func:`tsunami.model.scenario.run_region`
        for the scenario parameters accepted via ``run_kwargs``).
    cable : Cable
        Cable to record; must lie on ``region``'s grid.
    **run_kwargs
        Passed to :func:`~tsunami.model.scenario.run_region` (source,
        absorbing layer, ``t_end``, ...).  ``on_step`` is managed here.

    Returns
    -------
    CableTrace
        Times, SSHA samples, cable and the run result.

    Raises
    ------
    ValueError
        If the cable does not fit the region grid or ``on_step`` is
        passed in ``run_kwargs``.
    """
    rows = np.asarray(cable.rows)
    cols = np.asarray(cable.cols)
    if rows.size < 1 or rows.min() < 0 or rows.max() >= region.ny \
            or cols.min() < 0 or cols.max() >= region.nx:
        raise ValueError("the cable does not lie on this region's grid")
    if "on_step" in run_kwargs:
        raise ValueError("on_step is managed by cable_trace")

    # Default to keeping only the first and last 2-D fields: with the
    # cable sampled every step, a full history is usually dead weight.
    if "save_every" not in run_kwargs:
        dt = cfl_dt2d(region.h, region.dx, region.dy,
                      run_kwargs.get("cfl", DEFAULTS["cfl"]))
        n_steps = int(round(run_kwargs.get("t_end", DEFAULTS["t_end"]) / dt))
        run_kwargs["save_every"] = max(1, n_steps)

    samples = []

    def _collect(n, eta):
        # Fancy indexing copies just the cable nodes (nu floats).
        samples.append(eta[rows, cols])

    run = run_region(region, on_step=_collect, **run_kwargs)
    times = np.arange(run.n_steps + 1) * run.dt
    ssh = np.asarray(samples)
    return CableTrace(times=times, ssh=ssh, cable=cable, run=run)


def fk_spectrum(signal, dt, du, taper=True, pad=1):
    """Frequency-wavenumber spectrum of a cable trace.

    A 2-D FFT of ``signal`` (time along axis 0, cable along axis 1).
    A cable-wide wave that runs along the cable at apparent speed ``v``
    shows up on the line ``f = v k / (2 pi)``; a non-dispersive tsunami
    therefore concentrates on a straight line through the origin.

    Parameters
    ----------
    signal : array_like, shape (nt, nu)
        Cable record (e.g. strain or SSH), uniformly sampled in time.
    dt : float
        Time sampling [s] (``> 0``).
    du : float or array_like
        Node spacing along the cable [m], or the full arclength array
        ``u`` of length ``nu`` (from :class:`Cable`) -- then uniform
        spacing is checked, because the transform assumes it.
    taper : bool, optional
        Apply a separable Hann window (default) to suppress leakage.
    pad : int, optional
        Zero-pad factor along the cable axis (default 1 = none).  It
        interpolates the spectrum so short windows display smoothly, but
        it does **not** improve the true resolution: the wavenumber
        resolution is the aperture limit ``2 pi / L`` for a window of
        length ``L``.

    Returns
    -------
    f : numpy.ndarray, shape (nt,)
        Frequency [Hz], ascending (``fftshift``-ed).
    k : numpy.ndarray, shape (nu * pad,)
        Wavenumber [rad/m], ascending.  Sign convention: with time
        along axis 0, a wave running towards increasing ``u`` appears at
        ``k < 0`` for ``f > 0`` (and its mirror at ``k > 0, f < 0``).
    S : numpy.ndarray, shape (nt, nu * pad), complex
        The spectrum, scaled by ``dt du`` (approximating the continuous
        transform); plot ``20 log10 |S|``.

    Raises
    ------
    ValueError
        For a non-2-D signal, non-positive ``dt``/``du``, an arclength
        array of the wrong length, non-uniform cable spacing, or a
        ``pad`` that is not a positive integer.
    """
    if int(pad) != pad or int(pad) < 1:
        raise ValueError("pad must be a positive integer")
    pad = int(pad)
    s = np.asarray(signal, dtype=float)
    if s.ndim != 2:
        raise ValueError("signal must be 2-D: (time, cable)")
    if dt <= 0:
        raise ValueError("dt must be positive")
    u = np.atleast_1d(np.asarray(du, dtype=float))
    if u.size > 1:
        if u.size != s.shape[1]:
            raise ValueError("an arclength array must match the cable axis")
        steps = np.diff(u)
        if not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-9):
            raise ValueError("cable samples must be uniformly spaced "
                             "for the f-k spectrum")
        du_val = float(steps[0])
    else:
        du_val = float(u[0])
    if du_val <= 0:
        raise ValueError("du must be positive")
    if taper:
        s = s * (np.hanning(s.shape[0])[:, None]
                 * np.hanning(s.shape[1])[None, :])
    if pad > 1:
        s = np.pad(s, ((0, 0), (0, (pad - 1) * s.shape[1])))
    S = np.fft.fftshift(np.fft.fft2(s)) * dt * du_val
    f = np.fft.fftshift(np.fft.fftfreq(s.shape[0], d=dt))
    k = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(s.shape[1], d=du_val))
    return f, k, S


def spectrogram(signal, dt, window_s=2000.0, overlap=0.5):
    """Short-time Fourier transform of one cable point's record.

    Parameters
    ----------
    signal : array_like, shape (nt,)
        Record at a single cable node (e.g. strain vs time).
    dt : float
        Time sampling [s] (``> 0``).
    window_s : float, optional
        Analysis window length [s] (``> 0``, at least two samples);
        the frequency resolution is ``1 / window_s``.
    overlap : float, optional
        Segment overlap fraction in ``[0, 1)``.

    Returns
    -------
    t : numpy.ndarray
        Segment centre times [s].
    f : numpy.ndarray
        Frequencies [Hz], ascending.
    Sxx : numpy.ndarray, shape (len(f), len(t))
        Power spectral density (Hann window, no detrending); plot
        ``10 log10 (Sxx / Sxx.max())``.

    Raises
    ------
    ValueError
        For a bad ``dt``/``window_s``/``overlap`` or a record shorter
        than one window.
    """
    x = np.asarray(signal, dtype=float).ravel()
    if dt <= 0:
        raise ValueError("dt must be positive")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must lie in [0, 1)")
    nperseg = int(round(window_s / dt))
    if nperseg < 2:
        raise ValueError("window_s must span at least two samples")
    if nperseg > x.size:
        raise ValueError("record is shorter than one analysis window")
    noverlap = int(round(overlap * nperseg))
    f, t, Sxx = _signal.spectrogram(
        x, fs=1.0 / dt, window="hann", nperseg=nperseg, noverlap=noverlap,
        detrend=False, scaling="density",
    )
    return t, f, Sxx


def travel_time(region, start, end):
    """Long-wave travel time [s] along a straight path.

    Integrates ``ds / c`` with ``c = sqrt(g h)`` from the region's depth
    (nodes snapped along the segment, trapezoidal rule).

    Parameters
    ----------
    region : Region
        Region supplying the depth field.
    start, end : (float, float)
        Path endpoints ``(x, y)`` [m].

    Returns
    -------
    float
        Travel time [s] (0 for coincident endpoints).

    Raises
    ------
    ValueError
        If the path leaves the grid or crosses land.
    """
    x0, y0 = map(float, start)
    x1, y1 = map(float, end)
    length = float(np.hypot(x1 - x0, y1 - y0))
    if length == 0.0:
        return 0.0
    n = max(2, int(np.ceil(length / (0.5 * min(region.dx, region.dy)))) + 1)
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    cols = np.rint((xs - region.x[0]) / region.dx).astype(int)
    rows = np.rint((ys - region.y[0]) / region.dy).astype(int)
    if not (np.all((rows >= 0) & (rows < region.ny))
            and np.all((cols >= 0) & (cols < region.nx))):
        raise ValueError("the path leaves the grid")
    if not region.wet[rows, cols].all():
        raise ValueError("the path crosses land")
    c = np.sqrt(GRAVITY * region.h[rows, cols])
    return float(np.trapezoid(1.0 / c, dx=length / (n - 1)))
