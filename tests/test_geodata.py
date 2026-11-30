"""Tests for the rasterio-free geographic grid helpers (`geodata`).

Coverage:

* `GeoRef`: lon/lat -> metres -> lon/lat roundtrip, scale sanity;
* `land_mask`: the cutoff rule (water, land, the boundary, nodata),
  validation;
* `region_from_arrays`: mask/depth/orientation, NaN-as-land, the metre
  projection, validation;
* the package import stays rasterio-free (`import tsunami.model` works
  even without rasterio installed -- the browser path).

Run with ``pixi run test``.
"""

import numpy as np
import pytest

from tsunami.model.geodata import (
    EARTH_RADIUS,
    GeoRef,
    land_mask,
    region_from_arrays,
)


def _elevation_grid():
    """A small hand-built elevation grid: deep west, shelf, land east.

    Row 0 is the southern row, latitude increases with the row index.
    """
    lon = np.linspace(-130.0, -128.0, 5)     # 0.5 degree cells
    lat = np.linspace(34.0, 35.0, 3)         # 0.5 degree cells
    elevation = np.array(
        [
            [-4000.0, -3000.0, -2000.0, -50.0, 10.0],
            [-4500.0, -3500.0, -1500.0, -120.0, 25.0],
            [-5000.0, -4000.0, -1000.0, -300.0, -80.0],
        ]
    )
    return elevation, lon, lat


# ---------------------------------------------------------------------------
# GeoRef
# ---------------------------------------------------------------------------

def test_georef_roundtrip_and_scales():
    georef = GeoRef(lon0=-130.0, lat0=34.0, ref_lat=34.5)
    lon = np.array([-130.0, -129.0, -128.0])
    lat = np.array([34.0, 35.0, 36.0])
    x, y = georef.to_xy(lon, lat)
    # One degree of latitude is ~111 km; one of longitude less at 34.5 N.
    assert x[1] - x[0] == pytest.approx(
        EARTH_RADIUS * np.cos(np.radians(34.5)) * np.pi / 180.0
    )
    assert y[1] - y[0] == pytest.approx(EARTH_RADIUS * np.pi / 180.0)
    # Origin maps to (0, 0).
    assert (x[0], y[0]) == (0.0, 0.0)
    # Roundtrip.
    lon2, lat2 = georef.to_lonlat(x, y)
    np.testing.assert_allclose(lon2, lon)
    np.testing.assert_allclose(lat2, lat)


# ---------------------------------------------------------------------------
# land_mask
# ---------------------------------------------------------------------------

def test_land_mask_rule():
    elevation = np.array(
        [[-100.5, -100.0, -99.5], [0.0, 50.0, np.nan]]
    )
    mask = land_mask(elevation, h_min=100.0)
    # Water is strictly deeper than the cutoff; the boundary is land.
    np.testing.assert_array_equal(
        mask, [[False, True, True], [True, True, True]]
    )
    # A NaN (nodata) cell is land.
    assert mask[1, 2]


def test_land_mask_validation():
    with pytest.raises(ValueError, match="h_min"):
        land_mask(np.zeros((3, 3)), h_min=0.0)
    with pytest.raises(ValueError, match="2-D"):
        land_mask(np.zeros(5))


# ---------------------------------------------------------------------------
# region_from_arrays
# ---------------------------------------------------------------------------

def test_region_from_arrays_masks_depths_and_orientation():
    elevation, lon, lat = _elevation_grid()
    region, georef = region_from_arrays(elevation, lon, lat, h_min=100.0)

    # Wet = water deeper than the 100 m cutoff (column 3 only in row 1).
    np.testing.assert_array_equal(
        region.wet,
        [
            [True, True, True, False, False],
            [True, True, True, True, False],
            [True, True, True, True, False],
        ],
    )
    # Depth is -elevation on water, exactly 0 on land.
    assert region.h[0, 0] == 4000.0
    assert region.h[1, 3] == 120.0
    assert np.all(region.h[~region.wet] == 0.0)
    # Elevation is preserved (and finite where it was NaN).
    np.testing.assert_allclose(region.elevation[:2, :4],
                               elevation[:2, :4])
    # Orientation: rows south -> north, columns west -> east.
    assert region.dx > 0 and region.dy > 0
    lon0, lat0 = georef.to_lonlat(region.x[0], region.y[0])
    assert float(lon0) == pytest.approx(lon[0])
    assert float(lat0) == pytest.approx(lat[0])
    # The grid spacing matches the lon/lat cell size in metres.
    _, y1 = georef.to_xy(0.0, lat[1])
    _, y0 = georef.to_xy(0.0, lat[0])
    assert region.dy == pytest.approx(y1 - y0)


def test_region_from_arrays_nan_is_land():
    elevation, lon, lat = _elevation_grid()
    elevation = elevation.copy()
    elevation[1, 1] = np.nan
    region, _ = region_from_arrays(elevation, lon, lat)
    assert region.land[1, 1]
    assert region.elevation[1, 1] == 0.0     # cleaned to sea level


def test_region_from_arrays_matches_region_mask_rule():
    # The same rule as land_mask: wet == elevation < -h_min.
    elevation, lon, lat = _elevation_grid()
    region, _ = region_from_arrays(elevation, lon, lat, h_min=100.0)
    np.testing.assert_array_equal(
        region.wet, elevation < -100.0
    )


def test_region_from_arrays_validation():
    elevation, lon, lat = _elevation_grid()
    with pytest.raises(ValueError, match="2-D"):
        region_from_arrays(np.zeros(5), lon, lat)
    with pytest.raises(ValueError, match="columns"):
        region_from_arrays(elevation, lon[:-1], lat)
    with pytest.raises(ValueError, match="rows"):
        region_from_arrays(elevation, lon, lat[:-1])
    with pytest.raises(ValueError, match="strictly increasing"):
        region_from_arrays(elevation, lon[::-1], lat)
    with pytest.raises(ValueError, match="strictly increasing"):
        region_from_arrays(elevation, lon, np.array([35.0, 34.5, 34.0]))
    with pytest.raises(ValueError, match="h_min"):
        region_from_arrays(elevation, lon, lat, h_min=-1.0)


def test_package_import_is_rasterio_free():
    """`import tsunami.model` must not drag in rasterio (Pyodide path)."""
    import subprocess
    import sys

    code = (
        "import sys, tsunami.model;"
        " assert 'rasterio' not in sys.modules, 'rasterio was imported';"
        " from tsunami.model import region_from_arrays"
    )
    proc = subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
