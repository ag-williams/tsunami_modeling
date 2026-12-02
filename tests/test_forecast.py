"""Tests for the cable-based landfall prediction (Phase 6).

Everything the forecast chain needs, and nothing it must not see:

* `coast_cells` -- shoreline definition consistent with the simulator's
  land mask (and the map edge is *not* a shoreline);
* `coast_travel_time` -- the eikonal solution: exact for a grid-aligned
  front in constant depth, correct for a point front, and (when
  scikit-fmm is installed) cross-checked against its fast marching;
* `pick_arrival` -- first-break-gated peak picking of the zero-mean
  wavelet (first train only), including the unusable-record rules;
* `landfall_prediction` -- the prediction arithmetic, and the guard
  that its signature cannot accept any coastal output.
"""

import inspect

import numpy as np
import pytest

from tsunami.model.bathymetry2d import Region
from tsunami.model.forecast import (
    coast_cells,
    coast_targets,
    coast_travel_time,
    landfall_prediction,
    pick_arrival,
)

G = 9.81


def flat_tank(nx=60, ny=40, dx=1000.0, dy=1200.0, depth=500.0, land_cols=10):
    """Constant-depth box with a land strip along the west edge.

    The shore is the grid column ``land_cols`` (x-axis aligned), so the
    travel time is exactly ``(col - land_cols) * dx / c``.
    """
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    elev = np.full((ny, nx), -depth)
    elev[:, :land_cols] = 50.0
    wet = elev < -100.0
    region = Region(x=x, y=y, h=np.where(wet, -elev, 0.0), wet=wet,
                    elevation=elev, h_min=100.0)
    return region, land_cols


def wavelet(nt, dt, t0, sigma=150.0, amplitude=2.0):
    """The model's zero-mean Gaussian source wavelet in time."""
    t = np.arange(nt) * dt
    tau = t - t0
    return amplitude * (1.0 - tau**2 / (2.0 * sigma**2)) \
        * np.exp(-tau**2 / (2.0 * sigma**2))


# ---------------------------------------------------------------------------
# coast_cells
# ---------------------------------------------------------------------------

def test_coast_cells_are_the_shoreline():
    region, land_cols = flat_tank()
    coast = coast_cells(region)
    assert coast.shape == (region.ny, region.nx)
    # Only the first wet column touches land; the map edge is not land.
    assert set(np.unique(np.nonzero(coast)[1])) == {land_cols}
    assert coast.sum() == region.ny
    # Consistent with the simulator's land rule: coast cells are wet
    # and each has a non-wet 4-neighbour inside the grid.
    assert np.all(region.wet[coast])
    assert not np.any(coast[~region.wet])


def test_coast_cells_no_land_raises():
    x = np.arange(20) * 1000.0
    y = np.arange(15) * 1000.0
    elev = np.full((15, 20), -800.0)          # open ocean: no shore at all
    wet = elev < -100.0
    region = Region(x=x, y=y, h=np.where(wet, -elev, 0.0), wet=wet,
                    elevation=elev, h_min=100.0)
    assert coast_cells(region).sum() == 0
    with pytest.raises(ValueError):
        coast_travel_time(region)


# ---------------------------------------------------------------------------
# coast_travel_time
# ---------------------------------------------------------------------------

def test_travel_time_flat_tank_is_exact():
    region, land_cols = flat_tank()
    t = coast_travel_time(region)
    c = np.sqrt(G * 500.0)
    assert np.all(t[region.wet] >= 0)
    assert np.all(np.isinf(t[~region.wet]))      # land never computed
    assert np.all(t[:, land_cols] == 0.0)        # T = 0 on the shore
    col = 30
    expect = (col - land_cols) * 1000.0 / c
    np.testing.assert_allclose(t[:, col], expect, atol=1e-6)


def test_travel_time_refinement_converges():
    c = np.sqrt(G * 500.0)
    for nx, ny, dx, dy, land in ((60, 40, 1000.0, 1200.0, 10),
                                 (120, 80, 500.0, 600.0, 20),
                                 (240, 160, 250.0, 300.0, 40)):
        region, land_cols = flat_tank(nx, ny, dx, dy, land_cols=land)
        t = coast_travel_time(region)
        expect = (3 * land - land_cols) * dx / c
        np.testing.assert_allclose(t[:, 3 * land], expect, atol=1e-6)


def test_travel_time_point_front_accuracy():
    # One coast cell: the march expands radially; first-order FMM error
    # is a few percent of the crossing time away from the front.
    n = 81
    xs = (np.arange(n) - n // 2) * 1000.0
    elev = np.full((n, n), -500.0)
    wet = elev < -100.0
    region = Region(x=xs, y=xs, h=np.full((n, n), 500.0), wet=wet,
                    elevation=elev, h_min=100.0)
    coast = np.zeros((n, n), dtype=bool)
    coast[n // 2, n // 2] = True
    t = coast_travel_time(region, coast=coast)
    c = np.sqrt(G * 500.0)
    x, y = np.meshgrid(xs, xs)
    r = np.hypot(x, y)
    far = r > 5000.0
    rel = np.abs(t[far] - r[far] / c) / (r[far] / c)
    assert np.median(rel) < 0.05
    assert np.percentile(rel, 95) < 0.10


def test_travel_time_matches_skfmm():
    """Cross-check against scikit-fmm's fast marching (test oracle)."""
    skfmm = pytest.importorskip("skfmm")
    rng = np.random.default_rng(7)
    ny, nx = 90, 70
    x = np.arange(nx) * 800.0
    y = np.arange(ny) * 1100.0
    smooth = rng.normal(size=(ny, nx))
    from scipy.ndimage import gaussian_filter
    elev = -200.0 - 3000.0 * gaussian_filter(smooth, 6)
    elev[:, :12] = 50.0                       # land strip -> shore at col 12
    wet = elev < -100.0
    region = Region(x=x, y=y, h=np.where(wet, -elev, 0.0), wet=wet,
                    elevation=elev, h_min=100.0)
    coast = coast_cells(region)
    t = coast_travel_time(region, coast=coast)

    # Same problem for skfmm: front = coast cells, speed = sqrt(g h),
    # land masked out.  (dx is per *array axis*: rows are y, cols are x.)
    phi = np.where(coast, -1.0, 1.0)
    speed = np.sqrt(G * region.h)
    phi = np.ma.MaskedArray(phi, mask=~wet)
    speed = np.ma.MaskedArray(speed, mask=~wet)
    t_ref = np.ma.filled(
        skfmm.travel_time(phi, speed, dx=(1100.0, 800.0), order=2), np.nan)

    # skfmm anchors its front on the zero contour between cells while
    # this solver puts T = 0 at the coast cell centres, so the near-front
    # band differs by a half cell -- compare away from the front, where
    # both measure the same continuum solution.
    cmp = wet & np.isfinite(t) & np.isfinite(t_ref) & (t > 100.0)
    rel = np.abs(t[cmp] - t_ref[cmp]) / t_ref[cmp]
    assert cmp.sum() > 500
    assert np.median(rel) < 0.10
    assert np.percentile(rel, 95) < 0.20


# ---------------------------------------------------------------------------
# coast_targets
# ---------------------------------------------------------------------------

def test_coast_targets_walk_down_time():
    region, land_cols = flat_tank()
    t = coast_travel_time(region)
    rows = np.array([0, 7, 39])
    cols = np.array([30, 30, 55])
    tr, tc = coast_targets(t, rows, cols)
    assert np.all(tc == land_cols)              # nearest shore column
    assert np.all(tr == rows)                   # straight descent
    # A node already on the shore predicts that very cell.
    tr0, tc0 = coast_targets(t, [7], [land_cols])
    assert (tr0[0], tc0[0]) == (7, land_cols)


# ---------------------------------------------------------------------------
# pick_arrival
# ---------------------------------------------------------------------------

def test_pick_arrival_wavelet():
    dt = 5.0
    t0 = 600.0
    s = wavelet(400, dt, t0)
    arrival, valid = pick_arrival(s, dt)
    assert valid
    assert arrival == pytest.approx(t0, abs=2 * dt)


def test_pick_arrival_batch():
    dt = 5.0
    s = np.stack([wavelet(400, dt, t0) for t0 in (400.0, 800.0, 1200.0)],
                 axis=1)
    arrival, valid = pick_arrival(s, dt)
    assert valid.all()
    np.testing.assert_allclose(arrival, [400.0, 800.0, 1200.0], atol=2 * dt)


def test_pick_arrival_unusable_records():
    dt = 5.0
    s = np.zeros((400, 3))
    s[:, 0] = wavelet(400, dt, 300.0)           # good
    s[:, 1] = 1e-12 * wavelet(400, dt, 300.0)   # negligible amplitude
    s[:, 2] = wavelet(400, dt, 399.0 * dt)      # peaks at the record end
    arrival, valid = pick_arrival(s, dt, peak_floor=0.02)
    assert valid.tolist() == [True, False, False]
    # The good node still gets a sane time.
    assert arrival[0] == pytest.approx(300.0, abs=2 * dt)


def test_pick_arrival_first_train_wins():
    """A later, larger train (edge/reflected wave) must not move the
    pick: the wave "reaches" the place with the first train."""
    dt = 5.0
    s = wavelet(600, dt, 200.0, sigma=100.0)            # arrives first
    s = s + 2.0 * wavelet(600, dt, 700.0, sigma=100.0)  # bigger, later
    arrival, valid = pick_arrival(s, dt)
    assert valid
    assert arrival == pytest.approx(200.0, abs=2 * dt)


def test_pick_arrival_validation():
    with pytest.raises(ValueError):
        pick_arrival(np.zeros((10, 2)), 0.0)
    with pytest.raises(ValueError):
        pick_arrival(np.zeros((10, 2)), 1.0, level=0.0)
    with pytest.raises(ValueError):
        pick_arrival(np.zeros((10, 2)), 1.0, peak_floor=2.0)
    with pytest.raises(ValueError):
        pick_arrival(np.zeros((10, 2)), 1.0, edge=1.5)
    with pytest.raises(ValueError):
        pick_arrival(np.zeros((10, 2, 2)), 1.0)
    with pytest.raises(ValueError):
        pick_arrival(np.zeros(0), 1.0)


# ---------------------------------------------------------------------------
# landfall_prediction
# ---------------------------------------------------------------------------

def test_landfall_prediction_arithmetic():
    arrival = np.array([10.0, 20.0, 30.0])
    t_coast = np.array([5.0, 1.0, 7.0])
    out = landfall_prediction(arrival, t_coast)
    np.testing.assert_allclose(out["t_pred"], [15.0, 21.0, 37.0])
    assert out["earliest"] == pytest.approx(15.0)
    assert out["node"] == 0
    assert out["spread_range"] == pytest.approx(22.0)
    assert out["spread_std"] == pytest.approx(np.std([15.0, 21.0, 37.0]))
    assert out["n_valid"] == 3
    # Warning at the moment node i detects the wave is T_coast itself.
    assert arrival[1] + t_coast[1] - arrival[1] == t_coast[1]


def test_landfall_prediction_excludes_invalid():
    arrival = np.array([10.0, 20.0, 30.0])
    t_coast = np.array([5.0, 1.0, 7.0])
    out = landfall_prediction(arrival, t_coast, valid=[True, True, False])
    assert np.isnan(out["t_pred"][2])
    assert out["earliest"] == pytest.approx(15.0)
    assert out["n_valid"] == 2
    assert out["spread_range"] == pytest.approx(6.0)
    # Non-finite values are excluded even if flagged usable.
    out2 = landfall_prediction([10.0, np.nan], [5.0, 1.0])
    assert out2["earliest"] == pytest.approx(15.0)
    assert out2["n_valid"] == 1


def test_landfall_prediction_validation():
    with pytest.raises(ValueError):
        landfall_prediction([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        landfall_prediction([1.0, 2.0], [1.0, 2.0], valid=[True])
    with pytest.raises(ValueError):
        landfall_prediction([1.0], [1.0], valid=[False])


def test_prediction_accepts_no_coastal_output():
    """The forecast must not be able to read the truth: its signature
    takes only node arrivals and node coast travel times."""
    params = set(inspect.signature(landfall_prediction).parameters)
    assert params == {"arrival", "t_coast", "valid"}
