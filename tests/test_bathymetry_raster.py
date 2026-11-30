"""Tests for the real-bathymetry raster loader (Phase 4).

Coverage:

* `read_elevation`: georeferencing (axes, row flip), nodata -> NaN,
  geographic window selection, stride block-averaging;
* `land_mask`: the shallow-cutoff rule, NaN -> land, input validation;
* `region_from_raster`: mask/depth consistency, smoothing, the
  equirectangular projection (GeoRef round-trip), window passthrough;
* `run_region` / `sponge_layer` generalisations: the backwards-compatible
  alias and the `edges` parameter;
* the real dataset files in `bathymetry_data/` (skipped when absent):
  every file loads into a sane Region and runs stably.

Run with ``pixi run test``.
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from tsunami.model.bathymetry_raster import (
    GeoRef,
    land_mask,
    read_elevation,
    region_from_raster,
)
from tsunami.model.scenario import (
    run_modeled_region,
    run_region,
    sponge_layer,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "bathymetry_data"
REAL_FILES = ["california_coast.tiff", "cascadia_basin.tiff",
              "gulf_of_alaska.tiff", "Guatemala_basin.tiff",
              "mariana_trench.tiff"]


# ---------------------------------------------------------------------------
# Synthetic GeoTIFF fixtures
# ---------------------------------------------------------------------------

def write_raster(path, data, west, north, dlon, dlat, nodata=None):
    """Write a tiny EPSG:4326 elevation GeoTIFF (north-up)."""
    h, w = data.shape
    profile = dict(driver="GTiff", height=h, width=w, count=1,
                   dtype="float32", crs="EPSG:4326",
                   transform=from_origin(west, north, dlon, dlat))
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(np.float32), 1)
    return path


@pytest.fixture
def ramp_raster(tmp_path):
    """3 rows x 4 cols, values 0..11, 1-degree cells from (-10, 50)."""
    data = np.arange(12, dtype=float).reshape(3, 4)   # row 0 = north
    return write_raster(tmp_path / "ramp.tiff", data,
                        west=-10.0, north=50.0, dlon=1.0, dlat=1.0)


# ---------------------------------------------------------------------------
# read_elevation
# ---------------------------------------------------------------------------

def test_read_elevation_axes_and_row_flip(ramp_raster):
    """Values come back south-row-first with pixel-centre lon/lat axes."""
    elevation, lon, lat = read_elevation(ramp_raster)
    # rows flipped: first row is the raster's last row (value 8..11 -> 8..11
    # of the original row 2 = 8, 9, 10, 11)
    assert elevation.shape == (3, 4)
    np.testing.assert_allclose(elevation[0], [8, 9, 10, 11])
    np.testing.assert_allclose(elevation[-1], [0, 1, 2, 3])
    # pixel centres, increasing
    np.testing.assert_allclose(lon, [-9.5, -8.5, -7.5, -6.5])
    np.testing.assert_allclose(lat, [47.5, 48.5, 49.5])
    assert np.all(np.diff(lon) > 0) and np.all(np.diff(lat) > 0)


def test_read_elevation_nodata_and_nonfinite_become_nan(tmp_path):
    """Nodata cells come back as NaN (and are land later)."""
    data = np.array([[-9999.0, 1.0], [-2.0, -3.0]])
    path = write_raster(tmp_path / "nd.tiff", data,
                        west=0.0, north=2.0, dlon=1.0, dlat=1.0,
                        nodata=-9999.0)
    elevation, lon, lat = read_elevation(path)
    assert np.isnan(elevation[1, 0])        # flipped: [1,0] of the file
    assert elevation[1, 1] == pytest.approx(1.0)
    assert np.isfinite(elevation[0]).all()


def test_read_elevation_window_and_stride(tmp_path):
    """Windows select lon/lat subsets; stride averages blocks exactly."""
    data = np.arange(64, dtype=float).reshape(8, 8)     # row 0 = north
    path = write_raster(tmp_path / "big.tiff", data,
                        west=0.0, north=8.0, dlon=1.0, dlat=1.0)

    # window: lon [1, 5), lat [2, 6) -> cols 1..4, rows 2..5 (file order)
    elevation, lon, lat = read_elevation(path,
                                         window=(1.0, 5.0, 2.0, 6.0))
    assert elevation.shape == (4, 4)
    np.testing.assert_allclose(lon, [1.5, 2.5, 3.5, 4.5])
    np.testing.assert_allclose(lat, [2.5, 3.5, 4.5, 5.5])
    # rows flipped: the south-most row is file row 5, cols 1..4 -> 41..44
    np.testing.assert_allclose(elevation[0], np.arange(41, 45))
    np.testing.assert_allclose(elevation[-1], np.arange(17, 21))

    # stride 2 over the same window: mean of each 2x2 block
    coarse, clon, clat = read_elevation(path,
                                        window=(1.0, 5.0, 2.0, 6.0),
                                        stride=2)
    fine = elevation
    expected = fine.reshape(2, 2, 2, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(coarse, expected, rtol=1e-6)
    np.testing.assert_allclose(clon, [2.0, 4.0])
    np.testing.assert_allclose(clat, [3.0, 5.0])


def test_read_elevation_validation(tmp_path):
    """Bad stride/window and non-geographic rasters are rejected."""
    with pytest.raises(ValueError):
        read_elevation(ramp_raster_path(tmp_path), stride=0)
    with pytest.raises(ValueError):
        read_elevation(ramp_raster_path(tmp_path),
                       window=(5.0, 1.0, 0.0, 1.0))     # inverted
    with pytest.raises(ValueError):
        read_elevation(ramp_raster_path(tmp_path),
                       window=(100.0, 101.0, 0.0, 1.0))  # outside

    # a projected (metric) CRS must be refused
    data = np.zeros((2, 2))
    profile = dict(driver="GTiff", height=2, width=2, count=1,
                   dtype="float32", crs="EPSG:32610",
                   transform=from_origin(500e3, 4e6, 100.0, 100.0))
    with rasterio.open(tmp_path / "utm.tiff", "w", **profile) as dst:
        dst.write(data.astype(np.float32), 1)
    with pytest.raises(ValueError, match="geographic"):
        read_elevation(tmp_path / "utm.tiff")


def ramp_raster_path(tmp_path):
    """The 3x4 ramp raster of the fixture (for validation-only tests)."""
    data = np.arange(12, dtype=float).reshape(3, 4)
    return write_raster(tmp_path / "ramp2.tiff", data,
                        west=-10.0, north=50.0, dlon=1.0, dlat=1.0)


# ---------------------------------------------------------------------------
# land_mask -- the shallow-cutoff rule
# ---------------------------------------------------------------------------

def test_land_mask_rule():
    """Land = anything not deeper than the cutoff (incl. NaN)."""
    elevation = np.array([
        [-5000.0, -100.1],     # deep water | just deeper than the cutoff
        [-100.0, 0.0],         # exactly the cutoff | sea level
        [250.0, np.nan],       # land      | nodata
    ])
    land = land_mask(elevation, h_min=100.0)
    expected = np.array([
        [False, False],
        [True, True],
        [True, True],
    ])
    assert np.array_equal(land, expected)
    assert land.dtype == bool
    with pytest.raises(ValueError):
        land_mask(elevation, h_min=0.0)
    with pytest.raises(ValueError):
        land_mask(elevation.ravel())


# ---------------------------------------------------------------------------
# region_from_raster
# ---------------------------------------------------------------------------

def _shaped_raster(tmp_path):
    """A raster with a diagonal shore: deep water in the NW, land in the SE."""
    ny, nx = 20, 24
    ii, jj = np.mgrid[0:ny, 0:nx]
    elevation = -2000.0 + 90.0 * (ii + jj)       # row 0 = north (file order)
    return write_raster(tmp_path / "shore.tiff", elevation,
                        west=0.0, north=20.0, dlon=0.5, dlat=0.25)


def test_region_mask_depths_and_orientation(tmp_path):
    """wet follows the cutoff rule; rows run south -> north."""
    region, geo = region_from_raster(_shaped_raster(tmp_path), h_min=100.0)
    # consistency with the mask rule on the stored elevation
    assert np.array_equal(region.wet, ~land_mask(region.elevation, 100.0))
    assert np.all(region.h[region.wet] >= region.h_min)
    assert np.all(region.h[region.land] == 0.0)
    np.testing.assert_allclose(region.h[region.wet],
                               -region.elevation[region.wet])
    # orientation: y increases with latitude
    assert np.all(np.diff(region.y) > 0)
    lon, lat = geo.to_lonlat(region.x[0], region.y[0])
    assert lon == pytest.approx(geo.lon0) and lat == pytest.approx(geo.lat0)
    assert region.y[0] == pytest.approx(0.0)
    assert region.x[0] == pytest.approx(0.0)
    # both a wet and a land node exist in this synthetic shore
    assert region.wet.any() and region.land.any()


def test_georef_roundtrip(tmp_path):
    """to_xy / to_lonlat are exact inverses; origin maps to (0, 0)."""
    _, geo = region_from_raster(_shaped_raster(tmp_path))
    lon, lat = np.array([-1.5, 3.25]), np.array([10.0, 42.5])
    x, y = geo.to_xy(lon, lat)
    lon2, lat2 = geo.to_lonlat(x, y)
    np.testing.assert_allclose(lon2, lon, rtol=0, atol=1e-9)
    np.testing.assert_allclose(lat2, lat, rtol=0, atol=1e-9)
    x0, y0 = geo.to_xy(geo.lon0, geo.lat0)
    assert (x0, y0) == (0.0, 0.0)


def test_smoothing_softens_the_bed(tmp_path):
    """smooth_sigma > 0 removes grid-scale roughness; 0 keeps it raw."""
    rough = np.tile(np.array([[0.0, -400.0] * 10]), (10, 1))  # checkerboard
    path = write_raster(tmp_path / "rough.tiff", rough,
                        west=0.0, north=10.0, dlon=1.0, dlat=1.0)
    raw, _ = region_from_raster(path, h_min=50.0, smooth_sigma=0.0)
    smooth, _ = region_from_raster(path, h_min=50.0, smooth_sigma=1.5)
    # same mean depth, much smaller cell-to-cell jumps
    jump = lambda r: np.abs(np.diff(r.elevation, axis=1)).mean()
    assert jump(smooth) < 0.25 * jump(raw)


def test_region_from_raster_window(tmp_path):
    """The window is passed through to the read."""
    full, _ = region_from_raster(_shaped_raster(tmp_path))
    part, geo = region_from_raster(_shaped_raster(tmp_path),
                                   window=(2.0, 8.0, 16.0, 19.0))
    assert part.nx < full.nx and part.ny < full.ny
    lon, _ = geo.to_lonlat(part.x, np.zeros_like(part.x))
    assert lon.min() >= 2.0 - 1e-9 and lon.max() <= 8.0 + 1e-9


# ---------------------------------------------------------------------------
# scenario generalisations
# ---------------------------------------------------------------------------

def test_run_region_alias_and_edges():
    """The Phase 3 name stays valid; edges selects sponge sides."""
    assert run_modeled_region is run_region

    x = np.linspace(0.0, 100e3, 51)
    y = np.linspace(0.0, 80e3, 41)
    chi_right = sponge_layer(x, y, 20e3, 0.2, edges=("right",))
    assert chi_right.max() == pytest.approx(0.2)
    assert chi_right[20, -1] == pytest.approx(0.2)   # right wall
    assert chi_right[20, 0] == 0.0                   # left wall untouched
    assert chi_right[0, 25] == 0.0                   # bottom untouched

    chi_all = sponge_layer(x, y, 20e3, 0.2,
                           edges=("left", "right", "bottom", "top"))
    assert chi_all[0, 0] == pytest.approx(0.2)       # corner of two edges
    # default remains the Phase 3 three sides: right edge never damped
    chi_default = sponge_layer(x, y, 20e3, 0.2)
    assert chi_default[20, -1] == 0.0

    with pytest.raises(ValueError):
        sponge_layer(x, y, 20e3, 0.2, edges=())
    with pytest.raises(ValueError):
        sponge_layer(x, y, 20e3, 0.2, edges=("west",))


# ---------------------------------------------------------------------------
# the real dataset files
# ---------------------------------------------------------------------------

def _require(name):
    path = DATA_DIR / name
    if not path.exists():
        pytest.skip(f"{path} not present")
    return path


@pytest.mark.parametrize("name", REAL_FILES)
def test_real_files_load_and_are_sane(name):
    """Every dataset file loads into a finite, mixed water/land Region."""
    path = _require(name)
    region, geo = region_from_raster(path, stride=3, h_min=100.0)
    assert min(region.nx, region.ny) > 10
    assert np.isfinite(region.h).all()
    assert region.wet.any() and region.land.any()
    assert region.h[region.wet].min() >= region.h_min
    assert np.array_equal(region.wet, ~land_mask(region.elevation,
                                                 region.h_min))
    assert 0.0 < region.land.mean() < 1.0
    # the projected frame spans what the geographic axes promise
    assert region.x[-1] > 100e3 and region.y[-1] > 100e3


def test_california_coast_short_run():
    """The full California grid runs stably and keeps land at zero."""
    path = _require("california_coast.tiff")
    region, geo = region_from_raster(path, stride=3, h_min=100.0)
    sx, sy = geo.to_xy(-128.0, 35.2)      # deep water offshore
    res = run_region(region, source_x=sx, source_y=sy, source_sigma=30e3,
                     t_end=300.0,
                     edges=("left", "right", "bottom", "top"))
    assert np.all(np.isfinite(res.eta))
    assert np.all(res.eta[:, region.land] == 0.0)
    assert np.abs(res.eta).max() <= 2.5 * 2.0     # bounded
    assert res.dt > 0.0
