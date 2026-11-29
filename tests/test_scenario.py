"""Tests for the Phase 3 scenario: coastline masking, sponge, region run.

Coverage:

* the optional ``wet`` mask and ``damping`` field are backward
  compatible (bit-identical to the Phase 2 solver when switched off);
* **the reflecting coastline is correct**: a masked half-domain run must
  reproduce the *verified* full-domain solver whose initial condition is
  even about the shoreline (the method of images -- a no-flow line in a
  symmetric solution is exactly a reflecting wall).  This is the 2-D
  stand-in for an analytical solution of the masked problem;
* the masked (reflecting, undamped) region conserves the discrete wave
  energy to round-off -- the project's exact leapfrog invariant, which
  the closed water/land faces must not disturb;
* the absorbing layer removes outgoing waves with weak reflection and
  keeps the solution stable;
* land stays exactly at elevation 0 for all time;
* input validation of the source, sponge and run driver.

Run with ``pixi run test``.
"""

import numpy as np
import pytest

from tsunami.model.bathymetry2d import modeled_region
from tsunami.model.scenario import (
    DEFAULTS,
    run_modeled_region,
    seismic_source,
    sponge_layer,
)
from tsunami.model.solver2d import (
    cfl_dt2d,
    discrete_energy2d,
    flux_divergence2d,
    run_ctcs2d,
)


# ---------------------------------------------------------------------------
# Backward compatibility: the Phase 2 solver must be untouched.
# ---------------------------------------------------------------------------

def test_mask_and_damping_defaults_are_bit_identical_to_phase2():
    """wet=None / damping=None must be exactly the old code path."""
    rng = np.random.default_rng(0)
    h = np.full((9, 8), 4000.0)
    h[3:6, 5:] = 2000.0                      # variable depth, all wet
    eta = rng.normal(size=(9, 8))
    dx = dy = 500.0

    plain = flux_divergence2d(eta, h, dx, dy)
    masked = flux_divergence2d(eta, h, dx, dy, wet=np.ones_like(h, bool))
    assert np.array_equal(plain, masked)

    t0, e0 = run_ctcs2d(h, dx, dy, 1.0, eta, n_steps=20, save_every=1)
    t1, e1 = run_ctcs2d(h, dx, dy, 1.0, eta, n_steps=20, save_every=1,
                        damping=np.zeros_like(h))
    assert np.array_equal(t0, t1)
    assert np.array_equal(e0, e1)


# ---------------------------------------------------------------------------
# The reflecting coastline, verified against the unmasked solver.
# ---------------------------------------------------------------------------

def test_masked_shore_reproduces_symmetric_full_run():
    """A masked (land-covered) half must equal the mirror-symmetric run.

    Even initial data about the shoreline plane stays even forever, so
    the full-domain solution has zero normal flux there -- i.e. the
    shoreline acts as a reflecting wall.  The masked run must therefore
    reproduce the full-domain run restricted to the water, to round-off.
    The shoreline lies *between* columns ``nx//2 - 1`` and ``nx//2``
    (the mask closes that face), so the reference uses an even number
    of columns to place its symmetry plane on the same face.
    """
    nx, ny = 102, 41
    mirror = nx // 2 - 1                       # last water column = 50
    x = np.linspace(0.0, 200e3, nx)
    y = np.linspace(0.0, 80e3, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    h = np.full((ny, nx), 4000.0)
    dx, dy = x[1] - x[0], y[1] - y[0]

    # Gaussian bump plus its mirror image: even about the face
    # (mirror, mirror+1), where the mask's coastline sits.
    sigma, row0 = 8e3, ny // 2
    bump = lambda c: np.exp(-((X - x[c]) ** 2 + (Y - y[row0]) ** 2)
                            / (2.0 * sigma**2))
    eta_full = bump(mirror) + bump(nx - 1 - mirror)

    wet = np.zeros((ny, nx), bool)
    wet[:, : mirror + 1] = True
    eta_half = np.where(wet, eta_full, 0.0)

    dt = cfl_dt2d(h, dx, dy)
    n_steps = 600
    _, full = run_ctcs2d(h, dx, dy, dt, eta_full,
                         n_steps=n_steps, save_every=60)
    _, half = run_ctcs2d(h, dx, dy, dt, eta_half,
                         n_steps=n_steps, save_every=60, wet=wet)

    diff = np.abs(full[:, :, : mirror + 1] - half[:, :, : mirror + 1]).max()
    scale = np.abs(full).max()
    assert diff < 1e-12 * scale, (
        f"masked shore differs from the symmetric reference by {diff:.2e} m"
    )
    # Land must hold exactly zero throughout.
    assert np.all(half[:, ~wet] == 0.0)


def test_masked_region_conserves_energy_without_sponge():
    """Closed water/land faces keep the exact leapfrog energy invariant."""
    region = modeled_region(nx=101, ny=101, undulation=300.0)
    eta0 = seismic_source(region, 60e3, 100e3, 15e3, 2.0)
    dt = cfl_dt2d(region.h, region.dx, region.dy)
    n_steps = 400
    _, hist = run_ctcs2d(region.h, region.dx, region.dy, dt, eta0,
                         n_steps=n_steps, save_every=1, wet=region.wet)

    energies = np.array([
        discrete_energy2d(hist[i], hist[i + 1], hist[i - 1], region.h,
                          region.dx, region.dy, dt, wet=region.wet)
        for i in range(1, hist.shape[0] - 1)
    ])
    mean = energies.mean()
    assert mean > 0.0
    drift = (energies.max() - energies.min()) / mean
    assert drift < 1e-9, f"relative energy drift {drift:.2e} too large"


# ---------------------------------------------------------------------------
# The absorbing layer.
# ---------------------------------------------------------------------------

def _absorbing_box():
    """A constant-depth box whose interior band is outside every sponge.

    1.5 km grid over 150 km (x) by 120 km (y); the sponge strips are 40 km
    wide, so the core x in [40, 110] km, y in [40, 80] km is undamped and
    holds the source.  The right edge plays the role of the coastline
    (reflecting), the other three edges absorb.
    """
    nx, ny = 101, 81
    x = np.linspace(0.0, 150e3, nx)
    y = np.linspace(0.0, 120e3, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    h = np.full((ny, nx), 4000.0)
    u = ((X - 80e3) ** 2 + (Y - 60e3) ** 2) / (2.0 * 10e3**2)
    eta0 = (1.0 - u) * np.exp(-u)            # zero-mean wavelet
    return x, y, h, eta0


def test_sponge_absorbs_outgoing_waves_with_weak_reflection():
    """The sponge must drain the box while damping only the open edges.

    Once the pulse has crossed the layers, whatever energy remains in
    the box is the *reflected* part (the walls reflect, nothing else
    removes energy), so a small residual means weak reflection.  Note
    the diagnostic must use consecutively saved states.
    """
    x, y, h, eta0 = _absorbing_box()
    dx, dy = x[1] - x[0], y[1] - y[0]
    ny, nx = h.shape
    chi = sponge_layer(x, y, width=40e3, strength=0.15)
    assert chi.max() == pytest.approx(0.15)
    assert chi[ny // 2, nx // 2] == 0.0      # source sits in the core

    dt = cfl_dt2d(h, dx, dy)
    n_steps = int(round(1600.0 / dt))         # long enough to drain
    _, hist = run_ctcs2d(h, dx, dy, dt, eta0, n_steps=n_steps,
                         save_every=1, damping=chi)

    energies = np.array([
        discrete_energy2d(hist[i], hist[i + 1], hist[i - 1], h, dx, dy, dt)
        for i in range(1, hist.shape[0] - 1)
    ])
    # Almost everything left the box -> only a little came back.
    assert energies[-1] < 0.05 * energies[0], (
        f"residual energy {energies[-1] / energies[0]:.3f} of the initial "
        "(too much reflection)"
    )
    # Stable, bounded, and never gaining energy.
    assert np.all(np.isfinite(hist))
    assert np.abs(hist).max() <= 1.5 * np.abs(eta0).max()
    assert energies.max() <= energies[0] * (1.0 + 1e-6)

    # The control: the same box with no sponge conserves the energy.
    _, refl = run_ctcs2d(h, dx, dy, dt, eta0, n_steps=n_steps, save_every=1)
    e_ref = np.array([
        discrete_energy2d(refl[i], refl[i + 1], refl[i - 1], h, dx, dy, dt)
        for i in range(1, refl.shape[0] - 1)
    ])
    drift = (e_ref.max() - e_ref.min()) / e_ref.mean()
    assert drift < 1e-9


def test_sponge_layer_properties_and_validation():
    """Damping ramps only at the three open edges and validates input."""
    x = np.linspace(0.0, 200e3, 201)
    y = np.linspace(0.0, 200e3, 201)
    chi = sponge_layer(x, y, width=40e3, strength=0.2)
    assert chi.shape == (201, 201)
    assert 0.0 <= chi.min() and chi.max() <= 0.2
    assert chi[100, 100] == 0.0               # interior untouched
    assert chi[100, 0] == pytest.approx(0.2)  # left edge at full strength
    assert chi[0, 100] == pytest.approx(0.2)  # bottom edge
    assert chi[-1, 100] == pytest.approx(0.2)  # top edge
    assert chi[100, -1] == 0.0                # coast side: never damped
    # Monotone ramp: strongest at the wall, vanishing at the inner edge.
    profile = chi[100, :40]                  # along x at mid-y
    assert np.all(np.diff(profile) <= 1e-15)

    # Land is forced to zero damping.
    wet = np.zeros((201, 201), bool)
    wet[:, :150] = True
    chi_masked = sponge_layer(x, y, 40e3, 0.2, wet=wet)
    assert np.all(chi_masked[~wet] == 0.0)

    with pytest.raises(ValueError):
        sponge_layer(x, y, width=-1.0, strength=0.2)
    with pytest.raises(ValueError):
        sponge_layer(x, y, width=10e3, strength=1.0)   # unstable
    with pytest.raises(ValueError):
        sponge_layer(x, y, 10e3, 0.1, wet=np.zeros((5, 5), bool))


# ---------------------------------------------------------------------------
# The source and the region driver.
# ---------------------------------------------------------------------------

def test_seismic_source():
    """A zero-mean wavelet: peak = amplitude, land untouched, no net volume."""
    region = modeled_region(nx=101, ny=101)
    x0, y0, amp = 60e3, 100e3, 3.0
    eta0 = seismic_source(region, x0, y0, sigma=15e3, amplitude=amp)
    assert eta0.shape == region.h.shape
    assert np.all(eta0[region.land] == 0.0)
    # The peak sits on the water and reaches the requested amplitude.
    peak = np.unravel_index(np.argmax(eta0), eta0.shape)
    assert region.wet[peak]
    assert eta0[peak] == pytest.approx(amp, rel=1e-6)
    assert np.all(eta0 <= amp)
    # A gentle subsidence ring: real deformation has no net volume, and
    # a non-zero mean would leave a permanent uniform offset behind.
    # (The *discrete* sum only vanishes to the truncation of the domain
    # at ~4 sigma -- assert the mean is negligible against the peak.)
    assert eta0.min() < -0.1 * amp
    assert abs(eta0.mean()) < 1e-4 * abs(amp)

    with pytest.raises(ValueError):            # radius
        seismic_source(region, x0, y0, sigma=0.0)
    with pytest.raises(ValueError):            # source on land
        seismic_source(region, 190e3, 100e3, sigma=15e3)


def test_run_modeled_region_smoke():
    """A short region run is stable, finite and keeps land at zero."""
    region = modeled_region(nx=121, ny=121)
    res = run_modeled_region(region, t_end=300.0, absorb=True)

    n_saved = res.eta.shape[0]
    assert res.eta.shape == (n_saved, 121, 121)
    assert res.times.shape == (n_saved,)
    assert res.times[0] == 0.0 and np.all(np.diff(res.times) > 0.0)
    # The run lands on t_end within one step (n_steps is rounded).
    assert abs(res.times[-1] - 300.0) <= res.dt
    # CFL-limited, sensible step count, and a stable solution.
    assert res.dt > 0.0
    assert abs(res.n_steps - 300.0 / res.dt) <= 1.0
    assert np.all(np.isfinite(res.eta))
    amp0 = abs(DEFAULTS["amplitude"])
    assert np.abs(res.eta).max() <= 2.0 * amp0
    # Land is inert and the sponge field matches the request.
    assert np.all(res.eta[:, region.land] == 0.0)
    assert res.damping is not None and res.damping.max() > 0.0
    assert np.all(res.damping[region.land] == 0.0)
    # The wave actually moved away from the source (it is not a still lake).
    moved = np.abs(res.eta[-1]).max()
    assert 0.0 < moved < amp0

    # absorb=False leaves every boundary reflecting and no damping.
    res2 = run_modeled_region(region, t_end=300.0, absorb=False)
    assert res2.damping is None


def test_run_modeled_region_validation():
    """Bad scenario parameters are rejected up-front."""
    region = modeled_region(nx=61, ny=61)
    with pytest.raises(ValueError):
        run_modeled_region(region, t_end=0.0)
    with pytest.raises(ValueError):
        run_modeled_region(region, t_end=100.0, cfl=1.5)
    with pytest.raises(ValueError):            # source on land
        run_modeled_region(region, source_x=190e3, t_end=100.0)


def test_default_scenario_parameters_are_documented():
    """The notebook and the tests must quote the same defaults."""
    assert DEFAULTS["amplitude"] == 2.0
    assert 0.0 < DEFAULTS["sponge_strength"] < 1.0
    assert DEFAULTS["cfl"] == 0.9
    assert DEFAULTS["t_end"] > 0.0
