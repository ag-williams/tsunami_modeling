"""One-dimensional linear long-wave solver using the CTCS scheme.

Physics
-------
Under the assumptions of the project document (long wave h/lambda << 1,
small amplitude eta/h << 1, inviscid, frictionless, rigid static seabed,
flat Cartesian domain, no Coriolis), the linear shallow-water equations
reduce to the second-order wave-equation form

    d^2 eta / dt^2 = d/dx ( g h(x) d eta / dx )
                   = c^2 d^2 eta / dx^2 + 2 c (dc/dx) (d eta / dx),

with wave speed c = sqrt(g h).  The conservative (flux) form on the
left is what this solver discretises: the factor h(x) inside the
derivative is what produces shoaling when the depth varies.

Numerics (the document's CTCS update, 1-D)
-------------------------------------------
    eta_i^{n+1} = 2 eta_i^n - eta_i^{n-1}
        + (g dt^2 / dx^2) [ h_{i+1/2} (eta_{i+1}^n - eta_i^n)
                          - h_{i-1/2} (eta_i^n - eta_{i-1}^n) ]

with h_{i+1/2} = (h_i + h_{i+1}) / 2.  The bracket is the discrete flux
divergence of g h d eta/dx, so the scheme is conservative and second
order in space; leapfrog (CTCS) stepping is second order in time.

The first step is started from the second-order Taylor expansion

    eta^1 = eta^0 + dt * v^0 + (dt^2 / 2) * L(eta^0),

where L is the discrete operator implemented by ``flux_divergence`` and
v^0 is the initial velocity field (zero for the impulsive sources used
here, as assumed in the project document).

Stability: von Neumann analysis of leapfrog for the 1-D wave equation
gives dt <= dx / c_max.  ``cfl_dt`` returns a CFL-limited step with a
default safety factor of 0.9.  (The document quotes dx/(c_max sqrt(2)),
which is the 2-D limit for dx = dy -- relevant for Phase 2.)

Boundary conditions
-------------------
* ``"neumann"`` (default): zero normal flux d eta/dn = 0 -- reflective
  walls, as required by the project document.  The wall sits *on* the
  first/last grid node, so the boundary nodes act as half control
  volumes: their update divides the face flux by dx/2, which is exactly
  the mirrored-ghost treatment eta_{-1} = eta_1.  This is the second
  order discretisation of eta_x = 0 at the wall and, with the matching
  half-volume energy weights, conserves the discrete wave energy to
  round-off.
* ``"periodic"``: wrap-around fluxes, used for the travelling-wave
  validation.  The grid must not repeat the endpoint (pass
  ``x = arange(N) * dx``).

The module contains no I/O or plotting so that it stays legible,
verifiable, and portable (e.g. unchanged inside a browser via Pyodide).
"""

from __future__ import annotations

import numpy as np

# Gravitational acceleration, SI [m/s^2].
GRAVITY = 9.81

# Boundary-condition identifiers accepted by the solver.
NEUMANN = "neumann"   # d eta/dn = 0, reflective walls (project default)
PERIODIC = "periodic"  # wrap-around domain (travelling-wave tests)


def cfl_dt(h, dx, cfl=0.9):
    """Return a stable CTCS time step for the given grid.

    The leapfrog CTCS scheme is stable in 1-D for ``dt <= dx / c_max``
    with ``c_max = max(sqrt(g h))``.

    Parameters
    ----------
    h : array_like
        Water depth at the grid nodes [m]; must be non-negative and not
        all zero.
    dx : float
        Grid spacing [m].
    cfl : float, optional
        Safety factor in (0, 1].

    Returns
    -------
    float
        Time step [s].

    Raises
    ------
    ValueError
        If ``dx <= 0``, ``h`` is empty or contains negative depths,
        ``h`` is identically zero, or ``cfl`` is outside (0, 1].
    """
    h = np.asarray(h, dtype=float)
    if h.size == 0:
        raise ValueError("h must contain at least one depth")
    if np.any(h < 0):
        raise ValueError("depths must be non-negative")
    if h.max() <= 0:
        raise ValueError("maximum depth must be positive")
    if dx <= 0:
        raise ValueError("dx must be positive")
    if not 0.0 < cfl <= 1.0:
        raise ValueError("cfl must lie in (0, 1]")
    c_max = np.sqrt(GRAVITY * h.max())
    return cfl * dx / c_max


def flux_divergence(eta, h, dx, bc=NEUMANN):
    """Discrete operator ``L(eta) = d/dx ( g h d eta / dx )`` [m/s^2].

    This is the right-hand side of the wave equation, i.e. the term
    multiplied by ``dt^2`` in the CTCS update.  Spatially varying ``h``
    is handled by evaluating the flux with half-point depths
    ``h_{i+1/2} = (h_i + h_{i+1})/2``, which is what models shoaling.

    Parameters
    ----------
    eta : array_like
        Surface elevation at the nodes [m].
    h : array_like
        Water depth at the nodes [m], same shape as ``eta``.
    dx : float
        Grid spacing [m].
    bc : str, optional
        ``"neumann"`` (zero flux through the boundary faces; the first
        and last nodes lie on the walls) or ``"periodic"``.

    Returns
    -------
    numpy.ndarray
        ``L(eta)`` at the nodes [m/s^2], same shape as ``eta``.

    Raises
    ------
    ValueError
        For shape mismatch, fewer than two nodes, ``dx <= 0``, or an
        unknown boundary condition.
    """
    eta = np.asarray(eta, dtype=float)
    h = np.asarray(h, dtype=float)
    if eta.shape != h.shape:
        raise ValueError("eta and h must have the same shape")
    if eta.size < 2:
        raise ValueError("at least two grid nodes are required")
    if dx <= 0:
        raise ValueError("dx must be positive")

    if bc == PERIODIC:
        # Face fluxes F_{i+1/2} = g h_{i+1/2} (eta_{i+1} - eta_i)/dx with
        # wrap-around: the last face connects node N-1 back to node 0.
        h_half = 0.5 * (h + np.roll(h, -1))
        flux = GRAVITY * h_half * (np.roll(eta, -1) - eta) / dx
        # Node update: (F_{i+1/2} - F_{i-1/2}) / dx with wrapped indices.
        return (flux - np.roll(flux, 1)) / dx

    if bc == NEUMANN:
        # Face fluxes for the N-1 interior faces: F_{i+1/2} with i = 0..N-2.
        h_half = 0.5 * (h[1:] + h[:-1])
        flux = GRAVITY * h_half * (eta[1:] - eta[:-1]) / dx

        rhs = np.empty_like(eta)
        # Interior nodes: standard centred flux difference.
        rhs[1:-1] = (flux[1:] - flux[:-1]) / dx
        # Boundary nodes sit on the walls and act as half control
        # volumes (equivalently: mirrored ghost nodes eta_{-1} = eta_1,
        # eta_{N+1} = eta_{N-1}), so the face flux is divided by dx/2
        # and the flux through the outer boundary face is zero
        # (d eta/dn = 0, the no-flow condition from the document).
        rhs[0] = 2.0 * flux[0] / dx
        rhs[-1] = -2.0 * flux[-1] / dx
        return rhs

    raise ValueError(
        f"unknown bc {bc!r}; expected {NEUMANN!r} or {PERIODIC!r}"
    )


def run_ctcs(h, dx, dt, eta0, eta_t0=None, bc=NEUMANN, n_steps=1, save_every=1):
    """Integrate ``eta_tt = d/dx ( g h d eta / dx )`` with the CTCS scheme.

    Parameters
    ----------
    h : array_like
        Water depth at the nodes [m].  For ``bc="neumann"`` the first
        and last nodes lie on the domain boundaries; for
        ``bc="periodic"`` the endpoint must not be repeated.
    dx : float
        Grid spacing [m].
    dt : float
        Time step [s]; must satisfy the CFL limit ``dt <= dx / c_max``.
    eta0 : array_like
        Initial surface elevation eta(x, 0) [m], same shape as ``h``.
    eta_t0 : array_like, optional
        Initial velocity d eta/dt(x, 0) [m/s]; zeros if omitted
        (impulsive source, as assumed in the project document).
    bc : str, optional
        ``"neumann"`` (default) or ``"periodic"``.
    n_steps : int, optional
        Number of time steps to advance.
    save_every : int, optional
        Store the state every this many steps.  The initial state and
        the final state are always stored.

    Returns
    -------
    times : numpy.ndarray, shape (n_saved,)
        Saved times [s].
    eta : numpy.ndarray, shape (n_saved, n_nodes)
        Saved surface elevations [m].

    Raises
    ------
    ValueError
        For inconsistent shapes, unknown boundary condition, non-positive
        time step or step count, or a time step above the CFL limit.
    """
    h = np.asarray(h, dtype=float)
    eta0 = np.asarray(eta0, dtype=float)
    if eta0.shape != h.shape:
        raise ValueError("eta0 and h must have the same shape")
    if eta0.size < 2:
        raise ValueError("at least two grid nodes are required")
    if bc not in (NEUMANN, PERIODIC):
        raise ValueError(
            f"unknown bc {bc!r}; expected {NEUMANN!r} or {PERIODIC!r}"
        )
    if dx <= 0:
        raise ValueError("dx must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if int(n_steps) < 1:
        raise ValueError("n_steps must be at least 1")
    if int(save_every) < 1:
        raise ValueError("save_every must be at least 1")
    n_steps = int(n_steps)
    save_every = int(save_every)

    # Guard against an unstable step: the scheme blows up silently if the
    # CFL limit dx/c_max is exceeded, so refuse instead.
    c_max = np.sqrt(GRAVITY * h.max())
    if c_max <= 0:
        raise ValueError("maximum depth must be positive")
    if dt > (dx / c_max) * (1.0 + 1e-12):
        raise ValueError(
            f"dt={dt:g} s exceeds the 1-D CFL limit dx/c_max={dx / c_max:g} s"
        )

    if eta_t0 is None:
        v0 = np.zeros_like(eta0)
    else:
        v0 = np.asarray(eta_t0, dtype=float)
        if v0.shape != eta0.shape:
            raise ValueError("eta_t0 and eta0 must have the same shape")

    # Decide which steps to store: the initial state, every save_every
    # steps, and the final state.
    save_steps = sorted(set(range(0, n_steps + 1, save_every)) | {n_steps})
    times = np.array([s * dt for s in save_steps])
    eta_hist = np.empty((len(save_steps), eta0.size))
    eta_hist[0] = eta0

    # First step from the second-order Taylor expansion (leapfrog needs
    # two history levels; this supplies eta^1 consistently with eta_t0).
    eta_prev = eta0                            # eta^0
    eta_curr = eta0 + dt * v0 + 0.5 * dt**2 * flux_divergence(eta0, h, dx, bc)

    slot = 1  # next slot of eta_hist to fill (slot 0 holds eta^0)
    if save_steps[slot] == 1:
        eta_hist[slot] = eta_curr
        slot += 1

    for n in range(2, n_steps + 1):
        # Leapfrog: eta^{n+1} = 2 eta^n - eta^{n-1} + dt^2 L(eta^n).
        eta_next = 2.0 * eta_curr - eta_prev + dt**2 * flux_divergence(
            eta_curr, h, dx, bc
        )
        eta_prev, eta_curr = eta_curr, eta_next
        if slot < len(save_steps) and save_steps[slot] == n:
            eta_hist[slot] = eta_curr
            slot += 1

    return times, eta_hist


def discrete_energy(eta, eta_next, eta_prev, h, dx, dt):
    """Exactly conserved wave energy of a leapfrog (CTCS) state triple.

    The leapfrog scheme with a self-adjoint spatial operator conserves,
    at every half time level, the invariant

        E^{i+1/2} = 1/2 || (eta^{i+1} - eta^i)/dt ||^2_V
                  + 1/2 <eta^{i+1}, A eta^i>_V ,      A = -L,

    where ``<.,.>_V`` is the volume-weighted inner product (boundary
    nodes are half control volumes, sitting on the Neumann walls) and
    ``<u, A v>_V`` is the flux-gradient form
    ``g sum_faces h (du)(dv)/dx``.  This function returns the average of
    the two invariants adjacent to ``eta``, which is the same constant;
    for reflective boundaries it is conserved to round-off and is a
    sharp diagnostic for the validation tests.

    Parameters
    ----------
    eta : array_like
        Surface elevation at the middle level [m].
    eta_next, eta_prev : array_like
        Surface elevations one step later/earlier [m].
    h : array_like
        Water depth at the nodes [m].
    dx : float
        Grid spacing [m].
    dt : float
        Time step [s].

    Returns
    -------
    float
        Discrete energy per unit width [m^3/s^2].

    Notes
    -----
    Assumes ``bc="neumann"`` (half-volume boundary nodes).
    """
    eta = np.asarray(eta, dtype=float)
    eta_next = np.asarray(eta_next, dtype=float)
    eta_prev = np.asarray(eta_prev, dtype=float)
    h = np.asarray(h, dtype=float)

    # Half-step velocities (the natural leapfrog velocities).
    v_back = (eta - eta_prev) / dt
    v_fwd = (eta_next - eta) / dt
    weights = np.full(eta.shape, dx)
    weights[0] *= 0.5   # boundary nodes are half control volumes
    weights[-1] *= 0.5
    kinetic = 0.25 * np.sum(weights * (v_back**2 + v_fwd**2))

    # Cross-level potential: 1/4 (<eta_next, A eta> + <eta, A eta_prev>),
    # with <u, A v> = g sum_faces h (du)(dv)/dx (polarised flux form).
    h_face = 0.5 * (h[1:] + h[:-1])
    d_mid = eta[1:] - eta[:-1]
    d_next = eta_next[1:] - eta_next[:-1]
    d_prev = eta_prev[1:] - eta_prev[:-1]
    potential = 0.25 * GRAVITY * np.sum(
        h_face * (d_next * d_mid + d_mid * d_prev)
    ) / dx
    return float(kinetic + potential)
