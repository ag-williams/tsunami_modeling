"""Regression and accuracy tests for the 1-D CTCS solver.

These tests pin down the numerical behaviour that the notebooks rely on:

* second-order convergence to the exact standing-wave solution,
* a Gaussian pulse that travels at the physical wave speed
  ``c = sqrt(g h)``,
* near-conservation of the discrete wave energy with reflective walls,
* the sloping-beach eigenmode (variable bathymetry / shoaling),
* input validation (shapes, boundary conditions, CFL limit).

Run with ``pixi run test``.
"""

import numpy as np
import pytest

from tsunami.model.analytics1d import (
    sloping_beach_mode,
    sloping_beach_period,
    standing_wave,
    traveling_gaussian,
)
from tsunami.model.bathymetry1d import constant_depth, sloping_beach
from tsunami.model.solver1d import (
    GRAVITY,
    cfl_dt,
    discrete_energy,
    run_ctcs,
)

# ---------------------------------------------------------------------------
# Shared benchmark parameters (SI units).
# ---------------------------------------------------------------------------
H0 = 4000.0   # constant depth for the basin/Gaussian tests [m]
L = 100e3     # basin length [m]


def _basin_run(n_cells):
    """Run one full period of the n=1 standing wave; return max error.

    The standing wave starts at rest (eta_t = 0), which matches the
    document's impulsive-source assumption, and it satisfies the Neumann
    walls exactly, so the only error is the discretisation error.
    """
    dx = L / n_cells
    x = np.linspace(0.0, L, n_cells + 1)   # endpoint inclusive (walls)
    h = constant_depth(x, H0)
    c = np.sqrt(GRAVITY * H0)
    period = 2.0 * L / c                   # T = 2 pi / (c k), k = pi/L
    dt = cfl_dt(h, dx)
    n_steps = int(round(period / dt))

    eta0 = standing_wave(x, 0.0, H0, L, mode=1, amplitude=1.0)
    times, hist = run_ctcs(h, dx, dt, eta0, n_steps=n_steps, save_every=n_steps)
    exact = standing_wave(x, times[-1], H0, L, mode=1, amplitude=1.0)
    return float(np.max(np.abs(hist[-1] - exact)))


def test_standing_wave_second_order_convergence():
    """Max error at t = T must shrink like dx^2 as the grid is refined."""
    cells = np.array([100, 200, 400])
    errors = np.array([_basin_run(int(n)) for n in cells])
    assert np.all(np.isfinite(errors)) and np.all(errors > 0.0)

    # Empirical order of accuracy from successive refinements (factor 2).
    orders = np.log2(errors[:-1] / errors[1:])
    assert np.min(orders) > 1.8, (
        f"expected ~2nd-order convergence, measured orders {orders}"
    )


def test_standing_wave_energy_conserved():
    """The discrete wave energy must barely drift over two periods."""
    n_cells = 200
    dx = L / n_cells
    x = np.linspace(0.0, L, n_cells + 1)
    h = constant_depth(x, H0)
    c = np.sqrt(GRAVITY * H0)
    period = 2.0 * L / c
    dt = cfl_dt(h, dx)
    n_steps = int(round(2.0 * period / dt))

    eta0 = standing_wave(x, 0.0, H0, L, mode=1, amplitude=1.0)
    _, hist = run_ctcs(h, dx, dt, eta0, n_steps=n_steps, save_every=1)

    energies = np.array(
        [
            discrete_energy(hist[i], hist[i + 1], hist[i - 1], h, dx, dt)
            for i in range(1, hist.shape[0] - 1)
        ]
    )
    mean = energies.mean()
    assert mean > 0.0
    drift = (energies.max() - energies.min()) / mean
    assert drift < 1e-9, f"relative energy drift {drift:.2e} too large"


def test_gaussian_travels_at_wave_speed():
    """A right-moving pulse must stay close to the d'Alembert solution."""
    c = np.sqrt(GRAVITY * H0)
    period = 200e3        # periodic domain length [m]
    sigma, x0 = 8e3, 50e3
    dx = 500.0
    x = np.arange(0.0, period, dx)         # endpoint excluded (periodic)
    h = constant_depth(x, H0)
    dt = cfl_dt(h, dx)
    t_final = 400.0
    n_steps = int(round(t_final / dt))

    eta0 = traveling_gaussian(x, 0.0, H0, x0, sigma, period=period)
    # Right-moving initial condition: eta_t = -c eta_x.
    v0 = -c * (np.roll(eta0, -1) - np.roll(eta0, 1)) / (2.0 * dx)
    _, hist = run_ctcs(
        h, dx, dt, eta0, eta_t0=v0, bc="periodic",
        n_steps=n_steps, save_every=n_steps,
    )

    exact = traveling_gaussian(x, t_final, H0, x0, sigma, period=period)
    err = float(np.max(np.abs(hist[-1] - exact)))
    amp_ratio = float(np.max(np.abs(hist[-1])) / np.max(np.abs(exact)))
    peak_numeric = x[int(np.argmax(np.abs(hist[-1])))]
    peak_exact = x0 + c * t_final

    assert err < 0.05, f"max error {err:.3f} m too large"
    assert 0.9 < amp_ratio < 1.05, f"amplitude ratio {amp_ratio:.3f}"
    # The pulse must arrive where the wave speed says it should.
    assert abs(peak_numeric - peak_exact) < 1.5 * dx, (
        f"peak offset {abs(peak_numeric - peak_exact):.0f} m too large"
    )


def test_sloping_beach_eigenmode():
    """The solver must reproduce the Bessel eigenmode on a sloping bed."""
    alpha, length = 0.01, 100e3     # 1% slope, 100 km domain
    mode = 1
    dx = 500.0
    x = np.linspace(0.0, length, int(round(length / dx)) + 1)
    h = sloping_beach(x, alpha)
    dt = cfl_dt(h, dx)
    period = sloping_beach_period(alpha, length, mode=mode)
    n_steps = int(round(period / dt))

    eta0 = sloping_beach_mode(x, 0.0, alpha, length, mode=mode, amplitude=1.0)
    times, hist = run_ctcs(
        h, dx, dt, eta0, n_steps=n_steps, save_every=n_steps
    )
    exact = sloping_beach_mode(
        x, times[-1], alpha, length, mode=mode, amplitude=1.0
    )
    err = float(np.max(np.abs(hist[-1] - exact)))
    assert err < 0.01, f"max error {err:.4f} m too large"


def test_cfl_dt_and_stability_guard():
    """cfl_dt returns a stable step and run_ctcs refuses unstable steps."""
    x = np.linspace(0.0, L, 101)
    h = constant_depth(x, H0)
    dx = L / 100
    dt = cfl_dt(h, dx)
    c_max = np.sqrt(GRAVITY * H0)
    assert 0.0 < dt <= dx / c_max

    eta0 = np.zeros_like(x)
    with pytest.raises(ValueError):
        run_ctcs(h, dx, 10.0 * dx / c_max, eta0, n_steps=1)  # unstable


def test_input_validation():
    """Bad inputs raise ValueError instead of failing silently."""
    x = np.linspace(0.0, L, 11)
    h = constant_depth(x, H0)
    eta0 = np.zeros_like(x)
    dx = L / 10
    dt = cfl_dt(h, dx)

    with pytest.raises(ValueError):                      # unknown BC
        run_ctcs(h, dx, dt, eta0, bc="dirichlet", n_steps=1)
    with pytest.raises(ValueError):                      # shape mismatch
        run_ctcs(h[:-1], dx, dt, eta0, n_steps=1)
    with pytest.raises(ValueError):                      # bad time step
        run_ctcs(h, dx, -1.0, eta0, n_steps=1)
    with pytest.raises(ValueError):                      # zero depth
        cfl_dt(np.zeros(5), 100.0)
    with pytest.raises(ValueError):                      # empty grid
        cfl_dt([], 100.0)
    with pytest.raises(ValueError):                      # negative depth
        cfl_dt(np.array([10.0, -1.0]), 100.0)
