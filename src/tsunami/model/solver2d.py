"""Two-dimensional linear long-wave solver using the CTCS scheme.

Physics
-------
Same model as :mod:`tsunami.model.solver1d`, extended to two spatial
dimensions (the flat-Cartesian, no-Coriolis assumptions of the project
document make x and y equivalent):

    d^2 eta / dt^2 = d/dx ( g h d eta / dx ) + d/dy ( g h d eta / dy )

with wave speed c = sqrt(g h).  The conservative (flux) form handles
spatially varying bathymetry (shoaling) in both directions.

Numerics (the document's CTCS update, 2-D)
-------------------------------------------
    eta^{n+1} = 2 eta^n - eta^{n-1} + g dt^2 [
        ( h_{x+}(eta_{x+} - eta) - h_{x-}(eta - eta_{x-}) ) / dx^2
      + ( h_{y+}(eta_{y+} - eta) - h_{y-}(eta - eta_{y-}) ) / dy^2 ]

where ``x+``/``x-`` denote the neighbouring nodes along x (axis 1 of the
arrays) and ``y+``/``y-`` along y (axis 0), with half-point depths
``h_{x+} = (h + h_{x+})/2`` etc.  Second order in space and time,
leapfrog stepping, exactly the scheme written in the project document.

Array convention
----------------
Fields have shape ``(ny, nx)``: axis 0 is y (rows), axis 1 is x
(columns), so ``eta[i, j]`` is at ``(x_j, y_i)``.  ``dx`` is the spacing
along axis 1 and ``dy`` along axis 0.

Startup, boundaries and stability follow the 1-D module:

* first step: ``eta^1 = eta^0 + dt v^0 + (dt^2/2) L(eta^0)``;
* ``"neumann"``: zero normal flux on all four walls via mirrored ghost
  nodes -- edge nodes are half control volumes, corner nodes are quarter
  volumes (the per-axis half-cell rule composes at the corners);
* ``"periodic"``: wrap-around in both directions;
* stability: ``dt <= 1 / (c_max sqrt(1/dx^2 + 1/dy^2))``; for square
  cells (``dx = dy``) this is the document's ``dx / (c_max sqrt(2))``.
  ``cfl_dt2d`` returns a safety-factored step (default 0.9).

Two optional, physical extensions (Phase 3, the modelled region) are
available through keyword arguments that default to *off*, so the plain
scheme above stays bit-identical:

* ``wet`` -- a water mask.  Faces with a land node on either side carry
  zero flux, which is the no-flow coastline condition d eta/dn = 0: the
  wave reflects off land, and land nodes (all of whose faces are closed)
  stay exactly at their initial elevation.  The scheme is otherwise
  unchanged: the coastline simply becomes a closed interior face of the
  finite-volume stencil.
* ``damping`` -- an approximate absorbing layer ("sponge"): a
  Rayleigh-type damping term ``-2 gamma dt (eta^n - eta^{n-1})`` added to
  the CTCS update in a strip near the open edges, ramped smoothly from
  zero in the interior.  The term damps the local wave velocity (an
  exponential filter in time), it is stable for a per-step strength in
  ``[0, 1)``, and it is identically zero wherever ``damping`` is zero --
  in particular over the whole interior.  With damping on the discrete
  energy decays; with it off (the default) it is still exactly conserved.

Like the 1-D module, this file contains no I/O or plotting.
"""

from __future__ import annotations

import numpy as np

from .solver1d import GRAVITY, NEUMANN, PERIODIC

__all__ = ["GRAVITY", "NEUMANN", "PERIODIC", "cfl_dt2d",
           "flux_divergence2d", "run_ctcs2d", "discrete_energy2d"]


def cfl_dt2d(h, dx, dy, cfl=0.9):
    """Return a stable 2-D CTCS time step for the given grid.

    The leapfrog scheme is stable in 2-D for
    ``dt <= 1 / (c_max sqrt(1/dx^2 + 1/dy^2))``; for square cells this
    reduces to ``dx / (c_max sqrt(2))`` (the limit quoted in the
    project document).

    Parameters
    ----------
    h : array_like, shape (ny, nx)
        Water depth at the grid nodes [m]; non-negative, not all zero.
    dx, dy : float
        Grid spacings along x (axis 1) and y (axis 0) [m].
    cfl : float, optional
        Safety factor in (0, 1].

    Returns
    -------
    float
        Time step [s].

    Raises
    ------
    ValueError
        For non-positive spacings, empty/negative/all-zero depths, or
        ``cfl`` outside (0, 1].
    """
    h = np.asarray(h, dtype=float)
    if h.size == 0:
        raise ValueError("h must contain at least one depth")
    if np.any(h < 0):
        raise ValueError("depths must be non-negative")
    if h.max() <= 0:
        raise ValueError("maximum depth must be positive")
    if dx <= 0 or dy <= 0:
        raise ValueError("dx and dy must be positive")
    if not 0.0 < cfl <= 1.0:
        raise ValueError("cfl must lie in (0, 1]")
    c_max = np.sqrt(GRAVITY * h.max())
    return cfl / (c_max * np.sqrt(1.0 / dx**2 + 1.0 / dy**2))


def flux_divergence2d(eta, h, dx, dy, bc=NEUMANN, wet=None):
    """Discrete operator ``L(eta) = div( g h grad eta )`` [m/s^2].

    The right-hand side of the 2-D wave equation: the term multiplied by
    ``dt^2`` in the CTCS update.  Depth variations enter through the
    half-point fluxes, which is what models shoaling in 2-D.

    Parameters
    ----------
    eta : array_like, shape (ny, nx)
        Surface elevation at the nodes [m].
    h : array_like, shape (ny, nx)
        Water depth at the nodes [m], same shape as ``eta``.
    dx, dy : float
        Grid spacings along x (axis 1) and y (axis 0) [m].
    bc : str, optional
        ``"neumann"`` (zero flux through all four boundary faces; the
        edge/corner nodes lie on the walls) or ``"periodic"``.
    wet : array_like of bool, shape (ny, nx), optional
        Water mask: where both nodes of a face are wet the face carries
        its usual flux, and where either node is land the face flux is
        set to zero.  That closed face *is* the coastline condition
        d eta/dn = 0 (no flow), so the wave reflects off land -- the
        modelled shoreline of :mod:`tsunami.model.bathymetry2d`.  A land
        node has all of its faces closed, hence ``L = 0`` exactly and,
        when the initial elevation is zero on land, land stays exactly
        zero for all time.  ``None`` (default) means "all wet" and is
        bit-identical to no mask.  Masks are meant for ``bc="neumann"``.

    Returns
    -------
    numpy.ndarray
        ``L(eta)`` at the nodes [m/s^2], same shape as ``eta``.

    Raises
    ------
    ValueError
        For non-2-D inputs, shape mismatch, too-small grids, non-positive
        spacings, an unknown boundary condition, or a mask that is
        mis-shaped / marks no water at all.
    """
    eta = np.asarray(eta, dtype=float)
    h = np.asarray(h, dtype=float)
    if eta.ndim != 2 or h.ndim != 2:
        raise ValueError("eta and h must be 2-D arrays of shape (ny, nx)")
    if eta.shape != h.shape:
        raise ValueError("eta and h must have the same shape")
    if min(eta.shape) < 2:
        raise ValueError("at least two nodes are required along each axis")
    if dx <= 0 or dy <= 0:
        raise ValueError("dx and dy must be positive")
    if wet is not None:
        wet = np.asarray(wet, dtype=bool)
        if wet.shape != eta.shape:
            raise ValueError("wet must have the same shape as eta")
        if not wet.any():
            raise ValueError("wet must mark at least one node as water")

    if bc == PERIODIC:
        # Face fluxes with wrap-around in both directions.  The last x
        # face connects column nx-1 back to column 0, likewise for y.
        h_x = 0.5 * (h + np.roll(h, -1, axis=1))
        fx = GRAVITY * h_x * (np.roll(eta, -1, axis=1) - eta) / dx
        if wet is not None:
            # A face is open only if both of its nodes are water.
            fx = np.where(wet & np.roll(wet, -1, axis=1), fx, 0.0)
        divx = (fx - np.roll(fx, 1, axis=1)) / dx

        h_y = 0.5 * (h + np.roll(h, -1, axis=0))
        fy = GRAVITY * h_y * (np.roll(eta, -1, axis=0) - eta) / dy
        if wet is not None:
            fy = np.where(wet & np.roll(wet, -1, axis=0), fy, 0.0)
        divy = (fy - np.roll(fy, 1, axis=0)) / dy
        return divx + divy

    if bc == NEUMANN:
        # ---- x-direction (axis 1): faces between neighbouring columns --
        h_x = 0.5 * (h[:, 1:] + h[:, :-1])
        fx = GRAVITY * h_x * (eta[:, 1:] - eta[:, :-1]) / dx
        if wet is not None:
            # Close every water/land face: the reflecting coastline.
            fx = np.where(wet[:, 1:] & wet[:, :-1], fx, 0.0)
        divx = np.empty_like(eta)
        divx[:, 1:-1] = (fx[:, 1:] - fx[:, :-1]) / dx   # interior columns
        # Boundary columns sit on the walls: half control volumes, so the
        # face flux is divided by dx/2 and the outer flux is zero
        # (d eta/dn = 0, the no-flow condition from the document).
        # A land boundary column has zero flux through every face, so
        # this evaluates to zero (land is inert) -- as intended.
        divx[:, 0] = 2.0 * fx[:, 0] / dx
        divx[:, -1] = -2.0 * fx[:, -1] / dx

        # ---- y-direction (axis 0): faces between neighbouring rows ----
        h_y = 0.5 * (h[1:, :] + h[:-1, :])
        fy = GRAVITY * h_y * (eta[1:, :] - eta[:-1, :]) / dy
        if wet is not None:
            fy = np.where(wet[1:, :] & wet[:-1, :], fy, 0.0)
        divy = np.empty_like(eta)
        divy[1:-1, :] = (fy[1:, :] - fy[:-1, :]) / dy   # interior rows
        divy[0, :] = 2.0 * fy[0, :] / dy
        divy[-1, :] = -2.0 * fy[-1, :] / dy

        # Corner nodes get the half-volume rule in BOTH directions, which
        # is the correct quarter-volume treatment (each axis contributes
        # its own factor of 2 for the mirrored ghost nodes).  Note that an
        # *interior* coastline (a wet node next to land) keeps its full
        # control volume and simply loses one face: the shoreline then
        # lies between two nodes, which is the finite-volume statement of
        # d eta/dn = 0 there.
        return divx + divy

    raise ValueError(
        f"unknown bc {bc!r}; expected {NEUMANN!r} or {PERIODIC!r}"
    )


def run_ctcs2d(h, dx, dy, dt, eta0, eta_t0=None, bc=NEUMANN,
               n_steps=1, save_every=1, wet=None, damping=None,
               on_step=None):
    """Integrate the 2-D linear long-wave equation with the CTCS scheme.

    Parameters
    ----------
    h : array_like, shape (ny, nx)
        Water depth at the nodes [m].  For ``bc="neumann"`` the edge and
        corner nodes lie on the walls; for ``bc="periodic"`` the
        endpoints must not be repeated.
    dx, dy : float
        Grid spacings along x (axis 1) and y (axis 0) [m].
    dt : float
        Time step [s]; must satisfy the 2-D CFL limit.
    eta0 : array_like, shape (ny, nx)
        Initial surface elevation eta(x, y, 0) [m].
    eta_t0 : array_like, shape (ny, nx), optional
        Initial velocity d eta/dt(x, y, 0) [m/s]; zeros if omitted
        (impulsive source, as assumed in the project document).
    bc : str, optional
        ``"neumann"`` (default) or ``"periodic"``.
    n_steps : int, optional
        Number of time steps to advance.
    save_every : int, optional
        Store the state every this many steps.  The initial state and
        the final state are always stored.
    wet : array_like of bool, shape (ny, nx), optional
        Water mask passed to :func:`flux_divergence2d`: land nodes are
        excluded and the faces between water and land are closed
        (d eta/dn = 0), so the wave reflects off the coastline.  Start
        with elevation zero on land and land stays exactly zero.
        ``None`` (default) models a fully wet domain.
    damping : array_like, shape (ny, nx), optional
        Per-step damping strength chi (dimensionless, in ``[0, 1)``)
        applied as ``eta^{n+1} = ... - chi (eta^n - eta^{n-1})`` -- an
        approximate absorbing layer for the open edges (the project
        document's "approximate absorbing edges").  Build it with a
        profile that is zero over the interior so the modelled physics
        is untouched there; it must also be zero on land (it is, for
        :func:`tsunami.model.scenario.sponge_layer`).  ``None``
        (default) is the undamped, exactly energy-conserving scheme.
    on_step : callable, optional
        ``on_step(n, eta)`` is called with the *step number* ``n`` (from
        0 for the initial state to ``n_steps``) and the full field at
        that step, in addition to -- and independent of -- ``save_every``.
        Use it to record probes (e.g. a fibre-optic cable) at every step
        without storing the full history: extract and copy just the
        values you need, because the step arrays must not be modified
        and are freshly allocated every step (keeping them all would
        cost ``n_steps`` full fields).  ``None`` (default) disables the
        hook and is bit-identical to the plain scheme.

    Returns
    -------
    times : numpy.ndarray, shape (n_saved,)
        Saved times [s].
    eta : numpy.ndarray, shape (n_saved, ny, nx)
        Saved surface elevations [m].

    Raises
    ------
    ValueError
        For inconsistent shapes, non-2-D inputs, unknown boundary
        condition, non-positive time step/step count, a time step above
        the 2-D CFL limit, a mis-shaped mask, or a damping field that is
        mis-shaped or outside ``[0, 1)``.
    """
    h = np.asarray(h, dtype=float)
    eta0 = np.asarray(eta0, dtype=float)
    if eta0.ndim != 2 or h.ndim != 2:
        raise ValueError("eta0 and h must be 2-D arrays of shape (ny, nx)")
    if eta0.shape != h.shape:
        raise ValueError("eta0 and h must have the same shape")
    if min(eta0.shape) < 2:
        raise ValueError("at least two nodes are required along each axis")
    if bc not in (NEUMANN, PERIODIC):
        raise ValueError(
            f"unknown bc {bc!r}; expected {NEUMANN!r} or {PERIODIC!r}"
        )
    if dx <= 0 or dy <= 0:
        raise ValueError("dx and dy must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if int(n_steps) < 1:
        raise ValueError("n_steps must be at least 1")
    if int(save_every) < 1:
        raise ValueError("save_every must be at least 1")
    n_steps = int(n_steps)
    save_every = int(save_every)

    # The water mask is validated up-front (flux_divergence2d checks it
    # again, but failing before allocating history is friendlier).
    if wet is not None:
        wet = np.asarray(wet, dtype=bool)
        if wet.shape != eta0.shape:
            raise ValueError("wet must have the same shape as eta0")
        if not wet.any():
            raise ValueError("wet must mark at least one node as water")
    if damping is not None:
        damping = np.asarray(damping, dtype=float)
        if damping.shape != eta0.shape:
            raise ValueError("damping must have the same shape as eta0")
        if np.any(damping < 0.0) or np.any(damping >= 1.0):
            raise ValueError(
                "damping must lie in [0, 1): it removes a fraction chi of "
                "the last level increment, so chi >= 1 is unstable"
            )
    if on_step is not None and not callable(on_step):
        raise ValueError("on_step must be callable or None")

    # Refuse an unstable step instead of letting it blow up silently.
    c_max = np.sqrt(GRAVITY * h.max())
    if c_max <= 0:
        raise ValueError("maximum depth must be positive")
    dt_max = 1.0 / (c_max * np.sqrt(1.0 / dx**2 + 1.0 / dy**2))
    if dt > dt_max * (1.0 + 1e-12):
        raise ValueError(
            f"dt={dt:g} s exceeds the 2-D CFL limit {dt_max:g} s"
        )

    if eta_t0 is None:
        v0 = np.zeros_like(eta0)
    else:
        v0 = np.asarray(eta_t0, dtype=float)
        if v0.shape != eta0.shape:
            raise ValueError("eta_t0 and eta0 must have the same shape")

    # Steps to store: initial state, every save_every steps, and the
    # final state.
    save_steps = sorted(set(range(0, n_steps + 1, save_every)) | {n_steps})
    times = np.array([s * dt for s in save_steps])
    eta_hist = np.empty((len(save_steps),) + eta0.shape)
    eta_hist[0] = eta0
    if on_step is not None:
        on_step(0, eta0)

    # First step from the second-order Taylor expansion (supplies eta^1
    # consistently with eta_t0 for the two-level leapfrog scheme).  The
    # damping term needs a previous level and v0 is zero for the
    # impulsive sources used here, so it is omitted from this start-up
    # step (documented on `damping`).
    eta_prev = eta0
    eta_curr = (
        eta0 + dt * v0
        + 0.5 * dt**2 * flux_divergence2d(eta0, h, dx, dy, bc, wet=wet)
    )
    if on_step is not None:
        on_step(1, eta_curr)

    slot = 1
    if save_steps[slot] == 1:
        eta_hist[slot] = eta_curr
        slot += 1

    for n in range(2, n_steps + 1):
        # Leapfrog: eta^{n+1} = 2 eta^n - eta^{n-1} + dt^2 L(eta^n),
        # plus the optional sponge: -chi (eta^n - eta^{n-1}), i.e. a
        # Rayleigh damping of the local wave velocity.
        eta_next = 2.0 * eta_curr - eta_prev + dt**2 * flux_divergence2d(
            eta_curr, h, dx, dy, bc, wet=wet
        )
        if damping is not None:
            eta_next -= damping * (eta_curr - eta_prev)
        eta_prev, eta_curr = eta_curr, eta_next
        if on_step is not None:
            on_step(n, eta_curr)
        if slot < len(save_steps) and save_steps[slot] == n:
            eta_hist[slot] = eta_curr
            slot += 1

    return times, eta_hist


def discrete_energy2d(eta, eta_next, eta_prev, h, dx, dy, dt, wet=None):
    """Exactly conserved wave energy of a 2-D leapfrog (CTCS) state triple.

    The 2-D leapfrog scheme conserves, at every half time level, the
    invariant

        E^{i+1/2} = 1/2 || (eta^{i+1} - eta^i)/dt ||^2_V
                  + 1/2 <eta^{i+1}, A eta^i>_V ,      A = -L,

    where ``<.,.>_V`` is the volume-weighted inner product: control
    volumes are ``dx dy``, halved on the edges and quartered at the
    corners (the walls lie on those nodes).  The polarised flux form of
    ``<u, A v>_V`` sums the x-face flux-gradient products weighted by the
    *row* volume (halved on the top/bottom rows) and the y-face products
    weighted by the *column* volume (halved on the side columns).  This
    function returns the average of the two invariants adjacent to
    ``eta`` -- the same constant -- which is conserved to round-off for
    reflective boundaries and is a sharp validation diagnostic.

    Parameters
    ----------
    eta : array_like, shape (ny, nx)
        Surface elevation at the middle level [m].
    eta_next, eta_prev : array_like, shape (ny, nx)
        Surface elevations one step later/earlier [m].
    h : array_like, shape (ny, nx)
        Water depth at the nodes [m].
    dx, dy : float
        Grid spacings [m].
    dt : float
        Time step [s].
    wet : array_like of bool, shape (ny, nx), optional
        Water mask.  Land nodes are dropped from the kinetic norm (their
        elevation is zero there) and every water/land face is dropped
        from the potential -- exactly matching the closed faces of
        :func:`flux_divergence2d`, so a masked domain with reflective
        walls conserves this energy to round-off as well.  ``None``
        (default) treats the whole array as water.

    Returns
    -------
    float
        Discrete energy [m^4/s^2].

    Notes
    -----
    Assumes ``bc="neumann"`` (half/quarter-volume boundary nodes), and
    that the run conserves energy (no ``damping``).
    """
    eta = np.asarray(eta, dtype=float)
    eta_next = np.asarray(eta_next, dtype=float)
    eta_prev = np.asarray(eta_prev, dtype=float)
    h = np.asarray(h, dtype=float)
    if wet is not None:
        wet = np.asarray(wet, dtype=bool)
        if wet.shape != eta.shape:
            raise ValueError("wet must have the same shape as eta")

    # Half-step velocities (the natural leapfrog velocities).
    v_back = (eta - eta_prev) / dt
    v_fwd = (eta_next - eta) / dt
    weights = np.full(eta.shape, dx * dy)
    weights[0, :] *= 0.5    # edges are half control volumes ...
    weights[-1, :] *= 0.5
    weights[:, 0] *= 0.5    # ... and corners become quarter volumes
    weights[:, -1] *= 0.5
    if wet is not None:
        # Land holds no water, so it carries no energy.
        weights = np.where(wet, weights, 0.0)
    kinetic = 0.25 * np.sum(weights * (v_back**2 + v_fwd**2))

    # Cross-level potential: 1/4 (<eta_next, A eta> + <eta, A eta_prev>).
    # A face's weight is the volume of the cell it borders along the
    # *other* axis: x-faces carry the row weight (dy, or dy/2 on the
    # top/bottom rows), y-faces the column weight (dx, or dx/2 at the
    # side columns).  Water/land faces carry no flux, so they drop out.
    row_w = np.full(eta.shape[0], dy)
    row_w[0] *= 0.5
    row_w[-1] *= 0.5
    col_w = np.full(eta.shape[1], dx)
    col_w[0] *= 0.5
    col_w[-1] *= 0.5

    h_x = 0.5 * (h[:, 1:] + h[:, :-1])
    h_y = 0.5 * (h[1:, :] + h[:-1, :])
    if wet is not None:
        h_x = np.where(wet[:, 1:] & wet[:, :-1], h_x, 0.0)
        h_y = np.where(wet[1:, :] & wet[:-1, :], h_y, 0.0)
    d_mid_x = eta[:, 1:] - eta[:, :-1]
    d_mid_y = eta[1:, :] - eta[:-1, :]
    d_next_x = eta_next[:, 1:] - eta_next[:, :-1]
    d_next_y = eta_next[1:, :] - eta_next[:-1, :]
    d_prev_x = eta_prev[:, 1:] - eta_prev[:, :-1]
    d_prev_y = eta_prev[1:, :] - eta_prev[:-1, :]
    potential = 0.25 * GRAVITY * (
        np.sum(h_x * (d_next_x * d_mid_x + d_mid_x * d_prev_x)
               * row_w[:, None]) / dx
        + np.sum(h_y * (d_next_y * d_mid_y + d_mid_y * d_prev_y)
                 * col_w[None, :]) / dy
    )
    return float(kinetic + potential)
