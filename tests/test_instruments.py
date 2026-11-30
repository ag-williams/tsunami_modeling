"""Tests for the Phase 5 instrument layer (cable strain + DAS spectra).

Coverage:

* `straight_cable`: grid snapping, land clipping, arclength, tangent, and
  the land-gap case (a cable that would jump over land is flagged as
  non-uniform and refused by the f-k transform);
* `propagation_angle`: analytic angles for a hand-built cable;
* `strain_from_ssh`: the project equation against hand-computed values,
  its theta = 0/90 degree limits, the cosh(kh) factor, broadcasting and
  validation;
* `fk_spectrum`: recovers (k0, f0) of a synthetic plane wave (pinning
  the sign convention), rejects non-uniform cables;
* `resample_trace`: uniformises a staircase cable record exactly
  (linear fields survive interpolation), parameter and validation paths;
* the solver `on_step` hook: bit-identical to a save_every=1 history;
* `cable_trace`, `spectrogram`, `travel_time`: shapes, tone recovery,
  analytic travel time, validation.

Run with ``pixi run test``.
"""

import numpy as np
import pytest

from tsunami.model.bathymetry2d import Region, modeled_region
from tsunami.model.instruments import (
    LAME_LAMBDA,
    LAME_MU,
    POISSON_RATIO,
    SEAWATER_DENSITY,
    SEGMENT_LENGTH,
    YOUNGS_MODULUS,
    Cable,
    cable_segment,
    cable_trace,
    fk_spectrum,
    propagation_angle,
    resample_trace,
    seismic_strain_k,
    spectrogram,
    strain_from_ssh,
    straight_cable,
    travel_time,
)
from tsunami.model.solver2d import GRAVITY, run_ctcs2d


def _flat_region(nx=41, ny=21, lx=200e3, ly=100e3, depth=4000.0, wet=None):
    """A constant-depth Region (optionally with land)."""
    x = np.linspace(0.0, lx, nx)
    y = np.linspace(0.0, ly, ny)
    X, Y = np.meshgrid(x, y, indexing="xy")
    if wet is None:
        wet = np.ones((ny, nx), dtype=bool)
    h = np.where(wet, depth, 0.0)
    elevation = np.where(wet, -depth, 0.0)
    return Region(x=x, y=y, h=h, wet=wet, elevation=elevation, h_min=100.0)


# ---------------------------------------------------------------------------
# straight_cable
# ---------------------------------------------------------------------------

def test_straight_cable_geometry():
    """A grid-aligned cable is the row of wet nodes with uniform spacing."""
    region = modeled_region(nx=101, ny=101)      # dx = dy = 2 km
    cable = straight_cable(region, (20e3, 100e3), (180e3, 100e3))
    assert np.all(cable.rows == 50)              # y = 100 km is row 50
    assert cable.cols[0] == 10                   # x = 20 km
    assert np.all(np.diff(cable.cols) == 1)      # contiguous ...
    assert region.wet[cable.rows, cable.cols].all()   # ... and all water
    # ... and stops at the shoreline (x_shore = 150 km at this row)
    assert abs(cable.cols[-1] * region.dx - 150e3) <= region.dx
    assert cable.is_uniform
    assert cable.du == pytest.approx(region.dx)
    assert cable.u[0] == 0.0
    assert cable.u[-1] == pytest.approx((cable.cols[-1] - 10) * region.dx)
    assert cable.tangent == (1.0, 0.0)
    np.testing.assert_allclose(cable.h, region.h[50, cable.cols])


def test_straight_cable_land_gap_is_flagged():
    """A route crossing land is broken there and reports non-uniform u."""
    wet = np.ones((21, 41), dtype=bool)
    wet[:, 20:22] = False                        # a land stripe in the middle
    region = _flat_region(wet=wet)
    cable = straight_cable(region, (0.0, 50e3), (200e3, 50e3))
    assert cable.n == 39                         # 41 nodes minus 2 land
    assert not cable.is_uniform                  # one long jump remains
    with pytest.raises(ValueError, match="uniformly spaced"):
        fk_spectrum(np.zeros((8, cable.n)), dt=1.0, du=cable.u)


def test_straight_cable_validation():
    region = _flat_region()
    with pytest.raises(ValueError):
        straight_cable(region, (0.0, 50e3), (0.0, 50e3))       # zero length
    with pytest.raises(ValueError):                            # all land
        straight_cable(_flat_region(wet=np.zeros((21, 41), bool)),
                       (0.0, 50e3), (200e3, 50e3))


# ---------------------------------------------------------------------------
# cable_segment -- the adjustable analysis window
# ---------------------------------------------------------------------------

def test_cable_segment_geometry_and_widths():
    """Any start and any width; nodes and parent indices line up."""
    region = modeled_region(nx=101, ny=101)      # dx = 2 km
    cable = straight_cable(region, (20e3, 100e3), (180e3, 100e3))

    seg = cable_segment(cable, 40e3)             # default width 38.3 km
    assert seg.n == 20                           # floor(38.3/2) + 1 nodes
    assert seg.u[0] == pytest.approx(40e3)
    assert seg.u[-1] <= 40e3 + SEGMENT_LENGTH + 1e-6
    assert np.array_equal(seg.index, np.arange(20, 40))
    assert np.array_equal(seg.rows, cable.rows[seg.index])
    assert np.array_equal(seg.x, cable.x[seg.index])
    assert seg.is_uniform and seg.du == pytest.approx(cable.du)
    assert seg.tangent == cable.tangent

    # width is a free parameter (the parent's u = (col - 10) * 2 km)
    for length, n_expect in [(10e3, 6), (38.3e3, 20), (100e3, 51)]:
        s = cable_segment(cable, 20e3, length=length)
        assert s.n == n_expect
        assert s.u[0] == pytest.approx(20e3)
        assert s.u[-1] <= 20e3 + length + 1e-6
    # position is a free parameter too
    s2 = cable_segment(cable, 40e3, length=38.3e3)
    assert s2.n == 20 and s2.index[0] == 20
    s3 = cable_segment(cable, 80e3, length=38.3e3)
    assert s3.n == 20 and s3.index[0] == 40


def test_cable_segment_slices_a_collected_record():
    """Collect once on the full cable, analyse any window by slicing."""
    region = modeled_region(nx=61, ny=61)
    cable = straight_cable(region, (0.0, 100e3), (region.x[-1], 100e3))
    kwargs = dict(amplitude=2.0, source_x=60e3, source_y=100e3,
                  source_sigma=15e3, t_end=200.0)
    parent = cable_trace(region, cable, **kwargs)

    seg = cable_segment(cable, 40e3, length=38.3e3)
    sub = parent.ssh[:, seg.index]
    # the same nodes, read straight from a run on the segment itself
    direct = cable_trace(region, seg, **kwargs)
    np.testing.assert_array_equal(sub, direct.ssh)


def test_cable_segment_validation():
    region = modeled_region(nx=101, ny=101)
    cable = straight_cable(region, (20e3, 100e3), (180e3, 100e3))
    with pytest.raises(ValueError):
        cable_segment(cable, 40e3, length=-1.0)      # non-positive width
    with pytest.raises(ValueError):
        cable_segment(cable, -10e3)                  # before the start
    with pytest.raises(ValueError):
        cable_segment(cable, 120e3)                  # window past the end
    with pytest.raises(ValueError):
        cable_segment(cable, 40e3, length=1e3)       # fewer than two nodes


# ---------------------------------------------------------------------------
# propagation_angle
# ---------------------------------------------------------------------------

def _axis_cable():
    return Cable(rows=np.zeros(3, int), cols=np.arange(3),
                 x=np.array([0.0, 5.0, 10.0]), y=np.zeros(3),
                 u=np.array([0.0, 5.0, 10.0]), h=np.full(3, 4000.0),
                 tangent=(1.0, 0.0), index=np.arange(3))


def test_propagation_angle_analytic():
    """Angles from the radial wave direction to the cable axis."""
    theta = propagation_angle(_axis_cable(), (5.0, 5.0))
    # at (0, 0): radial is down-left -> theta = -135 deg
    # at (5, 0): radial is straight down     -> theta = -90 deg
    # at (10, 0): radial is down-right       -> theta = -45 deg
    np.testing.assert_allclose(theta, np.radians([-135.0, -90.0, -45.0]))
    np.testing.assert_allclose(np.cos(theta) ** 2, [0.5, 0.0, 0.5], atol=1e-15)
    with pytest.raises(ValueError):
        propagation_angle(_axis_cable(), (5.0, 0.0))   # source on a node


# ---------------------------------------------------------------------------
# strain_from_ssh -- the project equation
# ---------------------------------------------------------------------------

def test_strain_from_ssh_formula():
    """Against a hand-computed value and its limiting cases."""
    rho, lmbda, mu, nu, youngs = 1025.0, 4e9, 2e9, 0.23, 25e9
    ssh, h, k = 0.5, 0.0, 0.05          # cosh(k h) = 1
    bracket = 1.0 / (2.0 * (lmbda + mu)) + 2.0 * (1.0 - 2.0 * nu) / youngs
    expected = rho * GRAVITY * ssh * bracket

    eps = strain_from_ssh(ssh, h, 0.0, k)
    assert eps == pytest.approx(expected)
    # theta = 90 deg kills the seafloor term; only the isotropic term is left
    eps90 = strain_from_ssh(ssh, h, np.pi / 2.0, k)
    assert eps90 == pytest.approx(
        rho * GRAVITY * ssh * 2.0 * (1.0 - 2.0 * nu) / youngs)
    assert 0.0 < eps90 < eps
    # the cosh(k h) factor damps the deep-water response
    eps_deep = strain_from_ssh(ssh, 4500.0, 0.0, 4.71e-5)
    assert eps_deep == pytest.approx(expected / np.cosh(4.71e-5 * 4500.0))
    # linearity in the sea surface anomaly
    assert strain_from_ssh(2.0 * ssh, h, 0.0, k) == pytest.approx(2.0 * expected)


def test_strain_from_ssh_broadcasting_and_validation():
    ssh = np.ones((3, 4))
    h = np.linspace(100.0, 4000.0, 4)
    theta = np.linspace(0.0, np.pi, 4)
    out = strain_from_ssh(ssh, h, theta, 4.71e-5)
    assert out.shape == (3, 4)
    assert np.all(out > 0.0)

    with pytest.raises(ValueError):
        strain_from_ssh(ssh, h, theta, 4.71e-5, youngs=0.0)
    with pytest.raises(ValueError):
        strain_from_ssh(ssh, h, theta, 4.71e-5, lmbda=-3e9, mu=2e9)
    with pytest.raises(ValueError):
        strain_from_ssh(ssh, h, theta, -0.01)
    with pytest.raises(ValueError):
        strain_from_ssh(ssh, -h, theta, 4.71e-5)
    with pytest.raises(ValueError):
        strain_from_ssh(ssh, h, theta, 4.71e-5, rho=0.0)


def test_seismic_strain_k():
    assert seismic_strain_k(30e3) == pytest.approx(np.sqrt(2.0) / 30e3)
    with pytest.raises(ValueError):
        seismic_strain_k(0.0)


# ---------------------------------------------------------------------------
# fk_spectrum
# ---------------------------------------------------------------------------

def test_fk_spectrum_recovers_plane_wave():
    """A travelling wave lands at (f0, -k0): time axis 0, cable axis 1."""
    nt, nu, dt, du = 128, 64, 10.0, 100.0
    f0 = 6.0 / (nt * dt)                    # exactly frequency bin 6
    k0 = 2.0 * np.pi * 4.0 / (nu * du)      # exactly wavenumber bin 4
    t = np.arange(nt) * dt
    u = np.arange(nu) * du
    s = np.cos(k0 * u[None, :] - 2.0 * np.pi * f0 * t[:, None])

    f, k, S = fk_spectrum(s, dt, du)
    half = f > 0
    i, j = np.unravel_index(np.argmax(np.abs(S[half])), S[half].shape)
    assert f[half][i] == pytest.approx(f0)
    assert k[j] == pytest.approx(-k0, abs=2 * np.pi / (nu * du))
    # mirror symmetry of a real signal
    assert np.abs(S).max() == pytest.approx(
        np.abs(S[np.argmin(np.abs(f + f0)), np.argmin(np.abs(k - k0))]))
    # the full u array works as well and gives the same axes
    f2, k2, _ = fk_spectrum(s, dt, u)
    np.testing.assert_allclose(f2, f)
    np.testing.assert_allclose(k2, k)


def test_fk_spectrum_validation():
    s = np.zeros((16, 8))
    with pytest.raises(ValueError):
        fk_spectrum(s.ravel(), 1.0, 100.0)          # not 2-D
    with pytest.raises(ValueError):
        fk_spectrum(s, 0.0, 100.0)                  # bad dt
    with pytest.raises(ValueError):
        fk_spectrum(s, 1.0, 0.0)                    # bad du
    with pytest.raises(ValueError):
        fk_spectrum(s, 1.0, np.linspace(0, 700, 5))  # wrong length
    with pytest.raises(ValueError):
        fk_spectrum(s, 1.0, np.array([0.0, 100.0, 300.0, 400.0,
                                      500.0, 600.0, 700.0, 800.0]))


def test_fk_spectrum_padding_keeps_the_peak():
    """Zero-padding refines the k axis without moving the peak."""
    nt, nu, dt, du = 128, 32, 10.0, 500.0
    f0 = 5.0 / (nt * dt)                    # frequency bin 5
    k0 = 2.0 * np.pi * 3.0 / (nu * du)      # wavenumber bin 3
    t = np.arange(nt) * dt
    u = np.arange(nu) * du
    s = np.cos(k0 * u[None, :] - 2.0 * np.pi * f0 * t[:, None])

    for pad in (1, 8):
        f, k, S = fk_spectrum(s, dt, du, pad=pad)
        half = f > 0
        i, j = np.unravel_index(np.argmax(np.abs(S[half])), S[half].shape)
        assert f[half][i] == pytest.approx(f0)
        assert k[j] == pytest.approx(-k0, abs=2 * np.pi / (nu * du))
    f1, k1, _ = fk_spectrum(s, dt, du)
    f8, k8, _ = fk_spectrum(s, dt, du, pad=8)
    assert k8.size == 8 * k1.size and f8.size == f1.size

    with pytest.raises(ValueError):
        fk_spectrum(s, dt, du, pad=0)
    with pytest.raises(ValueError):
        fk_spectrum(s, dt, du, pad=2.5)


# ---------------------------------------------------------------------------
# on_step hook (solver) and cable_trace (scenario runner)
# ---------------------------------------------------------------------------

def test_on_step_matches_saved_history():
    """The hook sees exactly the states a save_every=1 history stores."""
    rng = np.random.default_rng(0)
    h = np.full((9, 8), 4000.0)
    eta0 = rng.normal(size=(9, 8))
    dx = dy = 500.0
    _, hist = run_ctcs2d(h, dx, dy, 1.0, eta0, n_steps=20, save_every=1)

    samples = []
    run_ctcs2d(h, dx, dy, 1.0, eta0, n_steps=20, save_every=20,
               on_step=lambda n, e: samples.append(e.copy()))
    assert len(samples) == 21                       # steps 0 .. 20
    np.testing.assert_array_equal(np.array(samples), hist)
    np.testing.assert_array_equal(samples[0], eta0)


def test_cable_trace_smoke():
    """Full cable collection: shapes, saved-field agreement, land inert."""
    region = modeled_region(nx=61, ny=61)
    cable = straight_cable(region, (0.0, 100e3), (region.x[-1], 100e3))
    trace = cable_trace(region, cable, amplitude=2.0, source_x=60e3,
                        source_y=100e3, source_sigma=15e3, t_end=200.0)

    n_steps = trace.run.n_steps
    assert trace.ssh.shape == (n_steps + 1, cable.n)
    assert trace.times.shape == (n_steps + 1,)
    np.testing.assert_allclose(trace.times,
                               np.arange(n_steps + 1) * trace.run.dt)
    assert np.all(np.isfinite(trace.ssh))
    assert trace.run.eta.shape[0] == 2              # history kept small
    # the trace matches the saved 2-D fields exactly
    np.testing.assert_array_equal(
        trace.ssh[0], trace.run.eta[0][cable.rows, cable.cols])
    np.testing.assert_array_equal(
        trace.ssh[-1], trace.run.eta[-1][cable.rows, cable.cols])
    assert region.wet[cable.rows, cable.cols].all()


def test_cable_trace_validation():
    region = modeled_region(nx=31, ny=31)
    cable = straight_cable(region, (0.0, 100e3), (region.x[-1], 100e3))
    with pytest.raises(ValueError):
        cable_trace(region, cable, t_end=10.0, on_step=lambda n, e: None)
    # a cable from another grid
    other = _flat_region()
    other_cable = straight_cable(other, (0.0, 50e3), (200e3, 50e3))
    with pytest.raises(ValueError):
        cable_trace(region, other_cable, t_end=10.0)


# ---------------------------------------------------------------------------
# spectrogram and travel_time
# ---------------------------------------------------------------------------

def test_spectrogram_recovers_tone():
    """A windowed tone peaks at its frequency and its time."""
    dt = 1.0
    t = np.arange(2000) * dt
    f0 = 0.05
    burst = np.exp(-0.5 * ((t - 1000.0) / 200.0) ** 2) * np.cos(2 * np.pi * f0 * t)
    tt, f, Sxx = spectrogram(burst, dt, window_s=400.0, overlap=0.5)
    i, j = np.unravel_index(np.argmax(Sxx), Sxx.shape)
    assert f[i] == pytest.approx(f0, abs=1.0 / 400.0)
    assert tt[j] == pytest.approx(1000.0, abs=250.0)
    assert np.all(Sxx >= 0.0)

    with pytest.raises(ValueError):
        spectrogram(burst, dt, window_s=0.1)        # shorter than 2 samples
    with pytest.raises(ValueError):
        spectrogram(burst[:10], dt, window_s=400.0)  # record shorter than window
    with pytest.raises(ValueError):
        spectrogram(burst, dt, window_s=400.0, overlap=1.0)
    with pytest.raises(ValueError):
        spectrogram(burst, 0.0)


def test_travel_time_constant_depth():
    """T = distance / c on a flat bottom; land crossing is refused."""
    region = _flat_region(nx=101, ny=3, depth=4000.0)
    c = np.sqrt(GRAVITY * 4000.0)
    t = travel_time(region, (0.0, 50e3), (200e3, 50e3))
    assert t == pytest.approx(200e3 / c, rel=1e-6)
    assert travel_time(region, (0.0, 50e3), (0.0, 50e3)) == 0.0

    wet = np.ones((3, 101), bool)
    wet[:, 50] = False
    with pytest.raises(ValueError):
        travel_time(_flat_region(nx=101, ny=3, wet=wet),
                    (0.0, 50e3), (200e3, 50e3))


def test_phase5_defaults_are_quoted_constants():
    """The notebook and the tests quote the same physical constants."""
    assert SEAWATER_DENSITY == 1025.0
    assert LAME_LAMBDA == 4.0e9 and LAME_MU == 2.0e9
    assert POISSON_RATIO == 0.23 and YOUNGS_MODULUS == 25.0e9
    assert SEGMENT_LENGTH == 38.3e3


# ---------------------------------------------------------------------------
# resample_trace
# ---------------------------------------------------------------------------

def test_resample_trace_uniform_passthrough():
    """A uniform record resamples to itself (default keeps nu samples)."""
    u = np.linspace(0.0, 100e3, 21)
    rec = np.random.default_rng(0).normal(size=(7, 21))
    out, u_out = resample_trace(rec, u)
    assert out.shape == rec.shape
    np.testing.assert_allclose(u_out, u)
    np.testing.assert_allclose(out, rec)


def test_resample_trace_linear_field_is_exact():
    """A staircase (non-uniform) cable with a linear field is exact.

    The oblique-cable case: alternating step sizes, uniform output grid.
    """
    u = np.array([0.0, 1.0, 3.0, 4.0, 8.0, 9.0, 12.0])
    # Two "time samples" of a field linear in u (plus a constant row).
    rec = np.vstack([2.0 * u + 1.0, np.full_like(u, 5.0)])
    out, u_out = resample_trace(rec, u)
    # Uniform output spanning the same interval.
    np.testing.assert_allclose(u_out, np.linspace(0.0, 12.0, u.size))
    assert np.allclose(np.diff(u_out), u_out[1] - u_out[0])
    # Linear interpolation reproduces linear fields exactly.
    np.testing.assert_allclose(out[0], 2.0 * u_out + 1.0)
    np.testing.assert_allclose(out[1], 5.0)
    # A resampled record is f-k ready: uniform spacing is accepted.
    f, k, S = fk_spectrum(out.T if False else out, dt=10.0,
                          du=u_out[1] - u_out[0])
    assert S.shape == out.shape


def test_resample_trace_n_and_du_parameters():
    u = np.array([0.0, 1.0, 3.0, 4.0, 8.0, 9.0, 12.0])
    rec = 2.0 * u + 1.0

    out, u_out = resample_trace(rec, u, n=25)
    assert out.shape == (25,) and u_out.shape == (25,)
    np.testing.assert_allclose(u_out, np.linspace(0.0, 12.0, 25))
    np.testing.assert_allclose(out, 2.0 * u_out + 1.0)

    out, u_out = resample_trace(rec, u, du=2.0)
    # round(12 / 2) + 1 = 7 uniform samples across the same interval.
    assert u_out.size == 7
    np.testing.assert_allclose(np.diff(u_out), 2.0)

    # 1-D in, 1-D out; 3-D leading axes pass through.
    rec3 = np.zeros((2, 3, u.size))
    out3, _ = resample_trace(rec3, u, n=9)
    assert out3.shape == (2, 3, 9)


def test_resample_trace_validation():
    u = np.array([0.0, 1.0, 3.0, 4.0])
    rec = np.zeros((5, 4))
    with pytest.raises(ValueError):
        resample_trace(rec, u, n=3, du=1.0)          # both given
    with pytest.raises(ValueError):
        resample_trace(rec, u[:-1])                  # axis mismatch
    with pytest.raises(ValueError):
        resample_trace(rec, np.array([0.0, 2.0, 1.0, 3.0]))  # not increasing
    with pytest.raises(ValueError):
        resample_trace(rec, np.array([0.0]))         # too short
    with pytest.raises(ValueError):
        resample_trace(rec, u, n=1)                  # n < 2
    with pytest.raises(ValueError):
        resample_trace(rec, u, du=0.0)               # du <= 0
