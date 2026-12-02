"""Cable-based tsunami landfall prediction.

The forecast chain is deliberately one-way: everything here consumes
only (a) the strain record collected along a fibre-optic cable and
(b) the bathymetry.  Nothing about the simulated wave field away from
the cable -- in particular the *true* arrival of the wave at the coast
-- may enter these functions, exactly as a real DAS warning system
could not.

The method:

1. :func:`coast_cells` finds the shoreline cells: the modelled water
   cells that touch the simulator's land (``elevation >= -h_min``, the
   same rule as :func:`tsunami.model.geodata.land_mask`).  These carry
   the coastal hazard, and the eikonal below is anchored on them.
2. :func:`coast_travel_time` solves the eikonal equation
   ``|grad T| = 1 / c`` with the shallow-water speed
   ``c = sqrt(g h)`` outward from the coastline by fast marching,
   giving ``T_coast(x, y)``: the minimum time a long wave needs to
   travel from any wet cell to the nearest shore point.  Only depth is
   used -- no knowledge of any particular event.
3. :func:`pick_arrival` picks, for every cable node, the arrival time
   of the wave from the node's strain trace.  The source is a
   zero-mean Gaussian wavelet and the record can hold several trains
   (direct wave, then reflected/edge waves), so the pick is the peak
   of the **first** wave train -- located by a first-break gate at a
   fraction of the peak amplitude -- never a leading-edge threshold
   and never a late train's maximum.
4. :func:`landfall_prediction` combines the two:
   ``t_pred,i = t_arrival,i + T_coast(node i)``.  The earliest such
   prediction over the nodes is the estimated landfall time; the
   spread across nodes is the uncertainty estimate.  At the moment a
   node detects the wave the warning time is simply ``T_coast(i)``.
"""

from __future__ import annotations

import heapq

import numpy as np

from .bathymetry2d import Region
from .solver2d import GRAVITY

__all__ = [
    "coast_cells",
    "coast_targets",
    "coast_travel_time",
    "landfall_prediction",
    "pick_arrival",
]


# ---------------------------------------------------------------------------
# Coastline
# ---------------------------------------------------------------------------

def coast_cells(region: Region) -> np.ndarray:
    """Boolean mask of the shoreline cells of ``region``.

    A coast cell is a *wet* cell with at least one non-wet 4-neighbour
    (cells outside the grid count as land).  With the model's land rule
    (``wet == elevation < -h_min``) this is the deepest contour of the
    modelled water: the set of cells the simulator treats as "shore",
    which is where ``T_coast`` is anchored and where the true arrival
    is measured for validation.

    Parameters
    ----------
    region : Region
        The modelled region.

    Returns
    -------
    numpy.ndarray, shape (ny, nx), bool
        ``True`` at the coast cells.
    """
    wet = np.asarray(region.wet, dtype=bool)
    if wet.shape != (region.ny, region.nx):
        raise ValueError("region.wet must have shape (ny, nx)")
    land = ~wet
    # Outside the grid is *not* land: the map edge is open water, not a
    # shoreline (an all-water region simply has no coast cells).
    lp = np.pad(land, 1, constant_values=False)
    land_neighbour = (
        lp[:-2, 1:-1] | lp[2:, 1:-1] | lp[1:-1, :-2] | lp[1:-1, 2:]
    )
    return wet & land_neighbour


# ---------------------------------------------------------------------------
# Eikonal travel time to the coast
# ---------------------------------------------------------------------------

def coast_travel_time(region: Region, coast: np.ndarray | None = None
                      ) -> np.ndarray:
    """Minimum travel time ``T_coast`` [s] from each wet cell to the shore.

    Solves the eikonal equation ``|grad T| = 1 / c`` with the
    shallow-water speed ``c = sqrt(g h)`` and the boundary condition
    ``T = 0`` on the coast cells, by fast marching outward from the
    coastline.  Land (and the ``h_min`` shallow cutoff) is masked
    exactly as the simulator masks it: ``T_coast`` is ``inf`` there and
    never updated.  Only depth enters -- the result depends on the
    region alone, not on any tsunami scenario.

    The discretisation is the standard first-order upwind scheme on the
    possibly anisotropic grid (``dx`` need not equal ``dy``): for each
    cell the neighbouring values ``a`` (x-direction) and ``b``
    (y-direction) give

    ``(T - a)^2 / dx^2 + (T - b)^2 / dy^2 = 1 / c^2``

    solved for the larger root, falling back to ``min(a + dx/c,
    b + dy/c)`` when only one direction is known.

    Parameters
    ----------
    region : Region
        The modelled region.
    coast : numpy.ndarray, optional
        Boolean coast mask (default :func:`coast_cells` of ``region``).

    Returns
    -------
    numpy.ndarray, shape (ny, nx)
        Travel time [s]; ``0`` on the coast cells, ``inf`` on land and
        on water that cannot be reached from the coastline.

    Raises
    ------
    ValueError
        For a bad ``coast`` shape, or a region with no wet coast cells
        (e.g. open ocean with no land anywhere).
    """
    wet = np.asarray(region.wet, dtype=bool)
    h = np.asarray(region.h, dtype=float)
    if coast is None:
        coast = coast_cells(region)
    coast = np.asarray(coast, dtype=bool)
    if coast.shape != wet.shape:
        raise ValueError("coast must have shape (ny, nx)")
    if not np.any(coast & wet):
        raise ValueError("the region has no wet coast cells to march from")
    if np.any(h[wet] <= 0):
        raise ValueError("wet cells must have positive depth")

    ny, nx = wet.shape
    dx, dy = float(region.dx), float(region.dy)
    speed = np.sqrt(GRAVITY * h)

    t = np.full((ny, nx), np.inf)
    accepted = np.zeros((ny, nx), dtype=bool)
    heap: list[tuple[float, int, int]] = []

    def update(i: int, j: int) -> float:
        """Upwind solve for cell (i, j) from its accepted neighbours."""
        c = speed[i, j]
        ax = min(t[i, j - 1] if j > 0 and accepted[i, j - 1] else np.inf,
                 t[i, j + 1] if j + 1 < nx and accepted[i, j + 1] else np.inf)
        ay = min(t[i - 1, j] if i > 0 and accepted[i - 1, j] else np.inf,
                 t[i + 1, j] if i + 1 < ny and accepted[i + 1, j] else np.inf)
        if not np.isfinite(ax) and not np.isfinite(ay):
            return np.inf
        if not np.isfinite(ax):
            return ay + dy / c
        if not np.isfinite(ay):
            return ax + dx / c
        px, py = ax / (dx * dx), ay / (dy * dy)
        q = px + py
        disc = q * q - (1.0 / (dx * dx) + 1.0 / (dy * dy)) \
            * (ax * px + ay * py - 1.0 / (c * c))
        if disc < 0.0:
            return min(ax + dx / c, ay + dy / c)
        return (q + float(np.sqrt(disc))) \
            / (1.0 / (dx * dx) + 1.0 / (dy * dy))

    def push_neighbours(i: int, j: int) -> None:
        for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= ni < ny and 0 <= nj < nx \
                    and wet[ni, nj] and not accepted[ni, nj]:
                val = update(ni, nj)
                if val < t[ni, nj]:
                    t[ni, nj] = val
                    heapq.heappush(heap, (val, ni, nj))

    # Seed: the front is the coastline itself (T = 0).
    ci, cj = np.nonzero(coast & wet)
    accepted[ci, cj] = True
    t[ci, cj] = 0.0
    for i, j in zip(ci.tolist(), cj.tolist()):
        push_neighbours(i, j)

    # March outward: accept the smallest trial value until none remain.
    while heap:
        val, i, j = heapq.heappop(heap)
        if accepted[i, j] or val > t[i, j]:
            continue
        accepted[i, j] = True
        t[i, j] = val
        push_neighbours(i, j)
    return t


def coast_targets(t_coast: np.ndarray, rows, cols):
    """Shore point each cable node's prediction actually refers to.

    ``T_coast`` decreases towards the shoreline; walking steepest
    descent from a node lands on the coast cell it can reach fastest,
    i.e. the coastal point that node's ``t_arrival + T_coast`` predicts.
    Used to compare each node against the true arrival *at its own*
    stretch of coast.

    Parameters
    ----------
    t_coast : numpy.ndarray, shape (ny, nx)
        Output of :func:`coast_travel_time`.
    rows, cols : array_like
        Node grid indices, shape (n,).

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Target coast-cell indices ``(rows, cols)``, shape (n,).  A node
        whose ``T_coast`` is ``inf`` maps to itself.
    """
    t = np.asarray(t_coast, dtype=float)
    ny, nx = t.shape
    rows = np.asarray(rows, dtype=int).ravel()
    cols = np.asarray(cols, dtype=int).ravel()
    if rows.shape != cols.shape:
        raise ValueError("rows and cols must have the same shape")
    out_r = rows.copy()
    out_c = cols.copy()
    for n in range(rows.size):
        i, j = int(rows[n]), int(cols[n])
        if not np.isfinite(t[i, j]):
            continue
        for _ in range(ny * nx):
            best, bi, bj = t[i, j], i, j
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= ni < ny and 0 <= nj < nx and t[ni, nj] < best:
                    best, bi, bj = t[ni, nj], ni, nj
            if bi == i and bj == j:
                break
            i, j = bi, bj
        out_r[n], out_c[n] = i, j
    return out_r, out_c


# ---------------------------------------------------------------------------
# Arrival picking (identical feature at cable nodes and at the coast)
# ---------------------------------------------------------------------------

def pick_arrival(signal, dt, *, level=0.2, peak_floor=0.02, edge=0.01):
    """Arrival time [s] of the wave: the peak of the first wave train.

    The source wavelet is zero-mean (``A (1 - r^2/2s^2) exp(-r^2/2s^2)``)
    with side lobes of only ~10% of its main peak, so a leading-edge
    threshold fires on the wrong part of the wavelet -- and a
    whole-record maximum can belong to a *later* train (reflected and
    edge waves are often larger near the shore than the direct wave).
    The pick therefore finds the first significant train behind a
    first-break gate at ``level`` of the record's peak amplitude and
    reports **that train's peak**.  For an isolated wavelet this is its
    main lobe; for a wavetrain it is the arrival, not the late maximum.

    **Use the same pick at the cable nodes and at the coast cells** --
    comparing different markers would bias every error below.

    Parameters
    ----------
    signal : array_like, shape (nt,) or (nt, n)
        Records vs time; axis 0 is time and axis 1 the cable nodes (or
        coast cells).
    dt : float
        Time sampling [s] (``> 0``).
    level : float, optional
        First-break gate, a fraction of the record's peak amplitude
        (default 20%): the first excursion above it is "the wave".  It
        must exceed the wavelet's side-lobe ratio (~10%) so the gate
        does not fire on the wrong lobe.
    peak_floor : float, optional
        A record is only usable if its peak exceeds this fraction of
        the largest peak in the batch (default 2%): nodes the wave
        barely strains (e.g. crossing perpendicular to the cable)
        carry no usable pick.
    edge : float, optional
        A pick in the first or last ``edge`` fraction of the record
        (default 1%) is treated as "wave not yet arrived" (or "already
        passing at record start") and marked unusable.

    Returns
    -------
    arrival : float or numpy.ndarray
        Arrival time [s]; scalar for a 1-D input, else shape (n,).
        Unusable records still get a time; check ``valid``.
    valid : bool or numpy.ndarray
        Usability flag; scalar for a 1-D input, else shape (n,).

    Raises
    ------
    ValueError
        For a bad ``dt``/``level``/``peak_floor``/``edge``, a wrong
        number of dimensions, or fewer than two samples in time.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    if not 0.0 < level <= 1.0:
        raise ValueError("level must lie in (0, 1]")
    if not 0.0 <= peak_floor <= 1.0:
        raise ValueError("peak_floor must lie in [0, 1]")
    if not 0.0 <= edge < 1.0:
        raise ValueError("edge must lie in [0, 1)")
    s = np.asarray(signal, dtype=float)
    one_dim = s.ndim == 1
    if one_dim:
        s = s[:, None]
    if s.ndim != 2:
        raise ValueError("signal must be 1-D or 2-D: (time, node)")
    nt, n = s.shape
    if nt < 2:
        raise ValueError("signal must have at least two samples in time")

    amp = np.abs(s)
    peak = amp.max(axis=0)
    arrival = np.zeros(n)
    edge_idx = max(1, int(round(float(edge) * nt)))
    batch_max = float(peak.max() if n else 0.0)
    valid = np.zeros(n, dtype=bool)
    for j in range(n):
        if peak[j] <= 0:
            continue
        thr = float(level) * float(peak[j])
        above = np.nonzero(amp[:, j] >= thr)[0]
        if above.size == 0:
            continue
        start = int(above[0])
        below = np.nonzero(amp[start + 1:, j] < thr)[0]
        stop = start + 1 + int(below[0]) if below.size else nt
        k = start + int(np.argmax(amp[start:stop, j]))
        arrival[j] = k * float(dt)
        valid[j] = (peak[j] > float(peak_floor) * batch_max) \
            and (edge_idx <= k < nt - edge_idx)

    if one_dim:
        return float(arrival[0]), bool(valid[0])
    return arrival, valid


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def landfall_prediction(arrival, t_coast, valid=None) -> dict:
    """Predicted landfall time at each cable node and across the cable.

    ``t_pred,i = t_arrival,i + T_coast,i``: the node saw the wave at
    ``t_arrival,i`` and the wave needs ``T_coast,i`` more seconds to
    reach the nearest shore.  The earliest prediction over the nodes is
    the estimated landfall; the spread across nodes is the uncertainty.
    At the moment node ``i`` detects the wave its remaining warning
    time is exactly ``T_coast,i``.

    Parameters
    ----------
    arrival : array_like, shape (n,)
        Node arrival times [s] from :func:`pick_arrival`.
    t_coast : array_like, shape (n,)
        ``T_coast`` sampled at the nodes [s].
    valid : array_like of bool, optional
        Node usability (default: all usable).  Nodes that are invalid
        or hold non-finite values are excluded from the aggregates.

    Returns
    -------
    dict
        ``t_pred`` (n,) with ``nan`` at unusable nodes, ``valid`` (n,)
        bool, ``earliest`` [s], ``node`` (index of the earliest),
        ``spread_std`` and ``spread_range`` [s], and ``n_valid``.

    Raises
    ------
    ValueError
        For mismatched shapes or when no usable node remains.
    """
    arrival = np.asarray(arrival, dtype=float).ravel()
    t_coast = np.asarray(t_coast, dtype=float).ravel()
    if arrival.shape != t_coast.shape:
        raise ValueError("arrival and t_coast must have the same shape")
    if valid is None:
        ok = np.ones(arrival.shape, dtype=bool)
    else:
        ok = np.asarray(valid, dtype=bool).ravel()
        if ok.shape != arrival.shape:
            raise ValueError("valid must match arrival")
    ok = ok & np.isfinite(arrival) & np.isfinite(t_coast)
    if not np.any(ok):
        raise ValueError("no usable node: nothing to predict from")

    t_pred = np.where(ok, arrival + t_coast, np.nan)
    preds = t_pred[ok]
    best = int(np.argmin(preds))
    node = int(np.flatnonzero(ok)[best])
    return {
        "t_pred": t_pred,
        "valid": ok,
        "earliest": float(preds[best]),
        "node": node,
        "spread_std": float(preds.std()),
        "spread_range": float(preds.max() - preds.min()),
        "n_valid": int(ok.sum()),
    }
