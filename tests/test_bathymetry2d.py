"""Tests for the Phase 3 modelled region (2-D bathymetry + land mask).

Coverage:

* grid/field shape conventions ((ny, nx), uniform x/y spacing);
* the coastline is exactly the simple analytic swell and land occupies
  a single contiguous block on the right-hand side;
* the depth shoals smoothly from ``h_deep`` offshore to ``h_min`` at the
  coast, is variable (not flat) and has gentle slopes everywhere;
* ``wet``/``elevation``/``h`` are mutually consistent (land is depth 0,
  water is at least the cutoff depth);
* determinism and input validation.

Run with ``pixi run test``.
"""

import numpy as np
import pytest

from tsunami.model.bathymetry2d import (
    COAST_WAVELENGTH,
    COAST_WOBBLE,
    COAST_X,
    modeled_region,
    shoreline,
)

# Default-region parameters used throughout (SI).
LX = LY = 200e3
H_MIN = 100.0
H_DEEP = 4000.0


@pytest.fixture(scope="module")
def region():
    """The default 401 x 401 modelled region (built once)."""
    return modeled_region()


def test_grid_and_field_shapes(region):
    """Fields are (ny, nx), coordinates uniform and increasing."""
    assert region.h.shape == (401, 401) == region.wet.shape
    assert region.elevation.shape == region.h.shape
    assert region.x.shape == (401,) and region.y.shape == (401,)
    assert region.nx == 401 and region.ny == 401
    assert region.dx == pytest.approx(LX / 400.0)
    assert region.dy == pytest.approx(LY / 400.0)
    assert np.all(np.diff(region.x) > 0) and np.all(np.diff(region.y) > 0)
    X, Y = region.X, region.Y
    assert X.shape == region.h.shape and Y.shape == region.h.shape
    assert np.array_equal(X, np.tile(region.x, (region.ny, 1)))
    assert np.array_equal(Y, np.tile(region.y[:, None], (1, region.nx)))
    assert np.array_equal(region.land, ~region.wet)


def test_coastline_is_the_simple_analytic_swell(region):
    """With the defaults the coast is exactly ``x = x_shore(y)``.

    This pins down the "very simple coastline" requirement: no islands,
    no bays, just the documented swell.
    """
    X, Y = region.X, region.Y
    expected_wet = X < shoreline(Y)
    assert np.array_equal(region.wet, expected_wet)


def test_land_is_one_contiguous_block_on_the_right(region):
    """Every row is water-then-land with a single transition (no islands)."""
    transitions = np.abs(np.diff(region.wet.astype(int), axis=1)).sum(axis=1)
    assert np.all(transitions == 1), "coastline must be a single shore line"
    # Every row starts in open ocean and ends on land (right edge) ...
    assert np.all(region.wet[:, 0]), "the offshore edge must be water"
    assert np.all(region.land[:, -1]), "the right edge must be land"
    # ... and the shore sits inside its nominal alongshore band.
    first_land = np.argmax(~region.wet, axis=1)   # first land column per row
    coast_x = region.x[first_land]
    assert np.all(coast_x >= COAST_X - COAST_WOBBLE - region.dx)
    assert np.all(coast_x <= COAST_X + COAST_WOBBLE + region.dx)


def test_depth_shoals_smoothly_and_is_variable(region):
    """Depth rises offshore, spans a wide range and is not flat."""
    h_wet = region.h[region.wet]

    # (a) range: at least the shallow cutoff, up to the deep ocean plus
    # the smooth undulation (documented as +/- `undulation`).
    assert h_wet.min() >= H_MIN
    assert h_wet.max() <= H_DEEP + 450.0 + 1e-6

    # (b) the mean cross-shore profile shoals strongly towards the
    # coast.  A strict point-by-point monotonicity is *not* required:
    # the gentle undulations (that is the "variable" part) make the mean
    # profile wiggle by hundreds of metres where the shelf is flat, so
    # we assert the trend instead: a linear fit along x must show depth
    # falling towards the coast, and the endpoints must differ by
    # kilometres.
    wet_only = np.where(region.wet, region.h, np.nan)
    prof = wet_only.mean(axis=0)              # NaN where a column is all land
    valid = ~np.isnan(prof)
    xs = region.x[valid]
    slope, intercept = np.polyfit(xs, prof[valid], 1)
    assert slope < 0.0, "mean depth must decrease towards the coast"
    assert prof[valid][0] - prof[valid][-1] > 2500.0
    assert prof[valid][0] > 3500.0 and prof[valid][-1] < 700.0

    # (c) variable: the undulations make the depth vary alongshore at
    # fixed x by hundreds of metres (i.e. not a purely 1-D shelf).
    cols = region.wet[:, 100]          # a wet column ~50 km offshore
    assert region.h[cols, 100].std() > 50.0
    assert h_wet.std() > 500.0


def test_depth_field_is_smooth(region):
    """No jumps between neighbouring water nodes: slopes stay gentle."""
    dx, dy = region.dx, region.dy
    open_x = region.wet[:, 1:] & region.wet[:, :-1]
    open_y = region.wet[1:, :] & region.wet[:-1, :]
    slope_x = np.abs(np.diff(region.h, axis=1))[open_x] / dx
    slope_y = np.abs(np.diff(region.h, axis=0))[open_y] / dy
    assert slope_x.max() < 0.15, f"x-slope too steep: {slope_x.max():.3f}"
    assert slope_y.max() < 0.15, f"y-slope too steep: {slope_y.max():.3f}"


def test_wet_elevation_and_depth_are_consistent(region):
    """wet == (elevation < -h_min); land has depth 0, water >= h_min."""
    assert region.h_min == H_MIN
    assert np.array_equal(region.wet, region.elevation < -region.h_min)
    assert np.all(region.h[region.land] == 0.0)
    assert np.all(region.h[region.wet] >= region.h_min)
    # Land spans the cutoff contour up to above sea level (so the map
    # shows real terrain on the right).
    land_elev = region.elevation[region.land]
    assert land_elev.min() >= -region.h_min
    assert land_elev.max() > 0.0, "land must rise above sea level somewhere"


def test_region_is_deterministic():
    """Two calls with the same arguments give bit-identical fields."""
    a = modeled_region(nx=61, ny=61, undulation=300.0)
    b = modeled_region(nx=61, ny=61, undulation=300.0)
    assert np.array_equal(a.h, b.h)
    assert np.array_equal(a.wet, b.wet)
    assert np.array_equal(a.elevation, b.elevation)


def test_shoreline_properties():
    """The shoreline stays within x_coast +- coast_wobble."""
    y = np.linspace(0.0, LY, 501)
    xs = shoreline(y, x_coast=100e3, coast_wobble=5e3,
                   coast_wavelength=COAST_WAVELENGTH)
    assert xs.shape == y.shape
    assert xs.min() >= 100e3 - 5e3 - 1e-6
    assert xs.max() <= 100e3 + 5e3 + 1e-6
    with pytest.raises(ValueError):
        shoreline(y, coast_wavelength=-1.0)
    with pytest.raises(ValueError):
        shoreline(y, coast_wobble=-1.0)


def test_modeled_region_input_validation():
    """Bad parameters are rejected with a clear error."""
    with pytest.raises(ValueError):          # too few nodes
        modeled_region(nx=2)
    with pytest.raises(ValueError):          # negative size
        modeled_region(lx=-1.0)
    with pytest.raises(ValueError):          # cutoff not positive
        modeled_region(h_min=0.0)
    with pytest.raises(ValueError):          # deep not deeper than cutoff
        modeled_region(h_deep=50.0, h_min=100.0)
    with pytest.raises(ValueError):          # slope below the sea
        modeled_region(shelf_length=-1.0)
    with pytest.raises(ValueError):          # land with no rise
        modeled_region(land_slope=0.0)
    with pytest.raises(ValueError):          # negative undulation
        modeled_region(undulation=-10.0)
    with pytest.raises(ValueError):          # coastline outside the box
        modeled_region(x_coast=10e3, coast_wobble=20e3)
