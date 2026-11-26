"""Regression and accuracy tests for the 2-D CTCS solver (Phase 2).

Coverage:

* second-order convergence to the exact 2-D standing-wave solution
  (both modes (1,1) and (2,1), so both axes are exercised);
* y-uniform reduction: a 2-D run with h = h(x) and y-uniform data must
  reproduce the verified 1-D solver to round-off (the rigorous check of
  the 2-D variable-depth flux machinery -- no closed-form 2-D
  variable-depth solution exists);
* point-source circular wave: mirror symmetry and wavefront speed;
* near-conservation of the discrete wave energy with reflective walls;
* 2-D CFL guard and input validation.

Run with ``pixi run test``.
"""

import numpy as np
import pytest

from tsunami.model.analytics1d import (
    sloping_beach_mode,
    sloping_beach_period,
)
from tsunami.model.analytics2d import standing_wave_2d, standing_wave_2d_period
from tsunami.model.bathymetry1d import sloping_beach
from tsunami.model.solver1d import (
    cfl_dt as cfl_dt1d,
    run_ctcs as run_ctcs1d,
)
from tsunami.model.solver2d import (
    GRAVITY,
    cfl_dt2d,
    discrete_energy2d,
    run_ctcs2d,
)

# ---------------------------------------------------------------------------
# Shared benchmark parameters (SI units).
# ---------------------------------------------------------------------------
H0 = 4000.0   # constant depth [m]
L = 100e3     # square basin side length [m]


def _standing_wave_error_2d(n_cells, mode_x, mode_y):
    """Max error at t = T for the 2-D standing wave on an n_cells grid."""
    dx = L / n_cells
    xs = np.linspace(0.0, L, n_cells + 1)
    X, Y = np.meshgrid(xs, xs, indexing="xy")   # (ny, nx), y along axis 0
    h = np.full(X.shape, H0)
    period = standing_wave_2d_period(H0, L, L, mode_x, mode_y)
    dt = cfl_dt2d(h, dx, dx)
    n_steps = int(round(period / dt))

    eta0 = standing_wave_2d(xs, xs, 0.0, H0, L, L,
                            mode_x=mode_x, mode_y=mode_y, amplitude=1.0)
    times, hist = run_ctcs2d(h, dx, dx, dt, eta0,
                             n_steps=n_steps, save_every=n_steps)
    # Compare at the *actual* final time: it differs from the nominal
    # period by up to dt/2, which would mask the discretisation error.
    exact = standing_wave_2d(xs, xs, times[-1], H0, L, L,
                             mode_x=mode_x, mode_y=mode_y, amplitude=1.0)
    return float(np.max(np.abs(hist[-1] - exact)))


@pytest.mark.parametrize("mode_x,mode_y", [(1, 1), (2, 1)])
def test_standing_wave_2d_second_order_convergence(mode_x, mode_y):
    """Max error at t = T must shrink like dx^2 under refinement."""
    cells = [50, 100, 200]
    errors = np.array([_standing_wave_error_2d(n, mode_x, mode_y)
                       for n in cells])
    assert np.all(np.isfinite(errors)) and np.all(errors > 0.0)

    orders = np.log2(errors[:-1] / errors[1:])
    assert np.min(orders) > 1.8, (
        f"expected ~2nd-order convergence for mode ({mode_x},{mode_y}), "
        f"measured orders {orders}"
    )


def test_y_uniform_reduction_matches_1d():
    """2-D run with y-uniform data must equal the 1-D solver run.

    With h = h(x) and an initial condition uniform in y, all y-derivatives
    are identically zero, so every row must evolve as a standalone 1-D
    run.  This is the rigorous variable-depth check for 2-D (the 2-D
    equation is not separable when h varies, so no closed form exists).
    """
    alpha, length, mode = 0.01, 100e3, 1
    dx = 500.0
    x1 = np.linspace(0.0, length, int(round(length / dx)) + 1)
    h1 = sloping_beach(x1, alpha)

    # Use the 2-D CFL step so the same dt is valid for both solvers.
    dt = cfl_dt2d(np.tile(h1, (3, 1)), dx, dx)
    period = sloping_beach_period(alpha, length, mode)
    n_steps = int(round(period / dt))
    save_every = max(1, n_steps // 10)

    eta0_1d = sloping_beach_mode(x1, 0.0, alpha, length,
                                 mode=mode, amplitude=1.0)
    times1, hist1 = run_ctcs1d(h1, dx, dt, eta0_1d,
                               n_steps=n_steps, save_every=save_every)

    # Same problem, replicated along y.
    ny = 17
    h2 = np.tile(h1, (ny, 1))
    eta0_2d = np.tile(eta0_1d, (ny, 1))
    times2, hist2 = run_ctcs2d(h2, dx, dx, dt, eta0_2d,
                               n_steps=n_steps, save_every=save_every)

    assert np.array_equal(times1, times2)
    # The y-flux is exactly zero at every step, so the runs should agree
    # to round-off (in practice bit-identical).
    diff = float(np.max(np.abs(hist2 - hist1[:, None, :])))
    assert diff < 1e-9, f"2-D run differs from 1-D by {diff:.2e} m"


def test_point_source_wavefront_speed_and_symmetry():
    """A circular pulse must stay circular and travel at c = sqrt(g h)."""
    domain, sigma, dx = 200e3, 8e3, 500.0
    n = int(round(domain / dx)) + 1
    xs = np.linspace(0.0, domain, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    xc = yc = 0.5 * domain
    h = np.full(X.shape, H0)
    c = np.sqrt(GRAVITY * H0)
    dt = cfl_dt2d(h, dx, dx)

    # Impulsive Gaussian bump at the centre, zero initial velocity.
    eta0 = np.exp(-((X - xc) ** 2 + (Y - yc) ** 2) / (2.0 * sigma**2))
    t_final = 400.0
    n_steps = int(round(t_final / dt))
    save_every = max(1, n_steps // 8)
    times, hist = run_ctcs2d(h, dx, dx, dt, eta0,
                             n_steps=n_steps, save_every=save_every)

    # (a) The solution must remain mirror-symmetric about both centre
    # axes (a square grid with a centred source cannot break symmetry).
    for state in hist:
        sym = max(
            np.max(np.abs(state - state[:, ::-1])),
            np.max(np.abs(state - state[::-1, :])),
        )
        assert sym < 1e-12, f"symmetry broken by {sym:.2e}"

    # (b) The outward ring peak must move at the wave speed.
    centre = n // 2
    peak_radii, peak_times = [], []
    for t, state in zip(times, hist):
        if t < 0.4 * t_final:      # skip the early, still-merging phase
            continue
        ray = state[centre, centre:]          # +x ray from the source
        peak_radii.append(xs[centre + int(np.argmax(ray))] - xc)
        peak_times.append(t)
    slope = float(np.polyfit(peak_times, peak_radii, 1)[0])
    assert abs(slope / c - 1.0) < 0.05, (
        f"ring speed {slope:.1f} m/s vs c = {c:.1f} m/s"
    )


def test_standing_wave_2d_energy_conserved():
    """The 2-D discrete wave energy must barely drift over two periods."""
    n_cells = 100
    dx = L / n_cells
    xs = np.linspace(0.0, L, n_cells + 1)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    h = np.full(X.shape, H0)
    period = standing_wave_2d_period(H0, L, L, 1, 1)
    dt = cfl_dt2d(h, dx, dx)
    n_steps = int(round(2.0 * period / dt))

    eta0 = standing_wave_2d(xs, xs, 0.0, H0, L, L,
                            mode_x=1, mode_y=1, amplitude=1.0)
    _, hist = run_ctcs2d(h, dx, dx, dt, eta0,
                         n_steps=n_steps, save_every=1)

    energies = np.array([
        discrete_energy2d(hist[i], hist[i + 1], hist[i - 1], h, dx, dx, dt)
        for i in range(1, hist.shape[0] - 1)
    ])
    mean = energies.mean()
    assert mean > 0.0
    drift = (energies.max() - energies.min()) / mean
    assert drift < 1e-9, f"relative energy drift {drift:.2e} too large"


def test_cfl2d_and_input_validation():
    """The 2-D CFL helper and solver reject bad inputs."""
    n = 11
    dx = dy = 10_000.0
    h = np.full((n, n), H0)
    eta0 = np.zeros((n, n))

    dt = cfl_dt2d(h, dx, dy)
    c_max = np.sqrt(GRAVITY * H0)
    assert 0.0 < dt <= 1.0 / (c_max * np.sqrt(1.0 / dx**2 + 1.0 / dy**2))

    with pytest.raises(ValueError):            # unstable step
        run_ctcs2d(h, dx, dy, 10.0 * dt, eta0, n_steps=1)
    with pytest.raises(ValueError):            # 1-D input
        run_ctcs2d(h.ravel(), dx, dy, dt, eta0.ravel(), n_steps=1)
    with pytest.raises(ValueError):            # shape mismatch
        run_ctcs2d(h[:-1], dx, dy, dt, eta0, n_steps=1)
    with pytest.raises(ValueError):            # unknown BC
        run_ctcs2d(h, dx, dy, dt, eta0, bc="dirichlet", n_steps=1)
    with pytest.raises(ValueError):            # bad time step
        run_ctcs2d(h, dx, dy, -1.0, eta0, n_steps=1)
    with pytest.raises(ValueError):            # bad spacing
        run_ctcs2d(h, 0.0, dy, dt, eta0, n_steps=1)
    with pytest.raises(ValueError):            # zero depth
        cfl_dt2d(np.zeros((5, 5)), 100.0, 100.0)
    with pytest.raises(ValueError):            # negative depth
        cfl_dt2d(np.array([[10.0, -1.0], [1.0, 1.0]]), 100.0, 100.0)
