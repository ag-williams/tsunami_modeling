r"""Geographic grid helpers that run anywhere NumPy runs (no rasterio).

This module holds the *rasterio-free* half of the real-bathymetry pipeline
so that the same code runs in the dev environment and in the browser
(Pyodide, which ships NumPy/SciPy but not rasterio):

* :class:`GeoRef` -- lon/lat <-> metre mapping (a local equirectangular
  projection about the grid's reference latitude).
* :func:`land_mask` -- the model's land rule: everything not water deeper
  than the shallow cutoff ``h_min`` is land.
* :func:`region_from_arrays` -- turn an already-loaded elevation grid
  (plus its lon/lat axes) into the :class:`~tsunami.model.bathymetry2d.Region`
  the solver consumes.

:mod:`tsunami.model.bathymetry_raster` builds on these to read GeoTIFFs
dev-side; the web application instead fetches *pre-exported* arrays
(see ``tools/export_regions.py``) and feeds them through
:func:`region_from_arrays` -- identical results, no GDAL in the browser.

Projection note: the solver assumes a flat Cartesian domain, so a local
equirectangular projection about the window's mid-latitude is used
(``x`` east, ``y`` north, in metres, uniform spacing, ``dx != dy`` in
general).  Its length distortion grows away from that reference latitude
(a few percent across a 12-degree window) -- fine for propagation studies,
but it is a documented approximation, not a geodetic projection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bathymetry2d import Region

__all__ = ["EARTH_RADIUS", "GeoRef", "land_mask", "region_from_arrays"]

# Mean Earth radius [m]; the equirectangular scale uses it at the window's
# reference latitude.  (The WGS84 ellipsoid differs by < 0.4%, smaller
# than the flat-Cartesian approximation the model itself makes.)
EARTH_RADIUS = 6371e3


@dataclass(frozen=True, eq=False)
class GeoRef:
    """Geographic reference frame of a loaded region.

    Maps lon/lat to the region's metre coordinates (and back): ``x = 0``
    at ``lon0`` and ``y = 0`` at ``lat0``, which are the longitude and
    latitude of the *first* (south-west) node of the returned grid.

    Attributes
    ----------
    lon0, lat0 : float
        Origin of the metre frame [degrees].
    ref_lat : float
        Reference latitude of the equirectangular scale [degrees].
    """

    lon0: float
    lat0: float
    ref_lat: float

    def to_xy(self, lon, lat):
        """Convert lon/lat [degrees] to metres east/north of the origin."""
        k_x = EARTH_RADIUS * np.cos(np.radians(self.ref_lat)) * np.pi / 180.0
        k_y = EARTH_RADIUS * np.pi / 180.0
        return (k_x * (np.asarray(lon, dtype=float) - self.lon0),
                k_y * (np.asarray(lat, dtype=float) - self.lat0))

    def to_lonlat(self, x, y):
        """Convert metres east/north of the origin back to lon/lat."""
        k_x = EARTH_RADIUS * np.cos(np.radians(self.ref_lat)) * np.pi / 180.0
        k_y = EARTH_RADIUS * np.pi / 180.0
        return (self.lon0 + np.asarray(x, dtype=float) / k_x,
                self.lat0 + np.asarray(y, dtype=float) / k_y)


def land_mask(elevation, h_min=100.0):
    """Boolean land mask of an elevation grid: True = land/excluded.

    The linear long-wave model stops at its shallow cutoff, so the
    modelled "land" is everything that is not water deeper than ``h_min``
    -- real coastlines, islands, the shallow strip the model cannot
    resolve, and any nodata cell.  Water/land faces of the solver are
    closed (d eta/dn = 0), so this mask is the reflecting coastline.

    Parameters
    ----------
    elevation : array_like
        Bed elevation [m], positive up (NaN allowed).
    h_min : float, optional
        Minimum modelled depth [m] (``> 0``).

    Returns
    -------
    numpy.ndarray, dtype bool, same shape as ``elevation``
        True where the node is land (excluded from the computation).

    Raises
    ------
    ValueError
        For ``h_min <= 0`` or a non-2-D grid.
    """
    if h_min <= 0:
        raise ValueError("h_min must be positive")
    e = np.asarray(elevation, dtype=float)
    if e.ndim != 2:
        raise ValueError("elevation must be a 2-D array")
    wet = np.isfinite(e) & (e < -float(h_min))
    return ~wet


def region_from_arrays(elevation, lon, lat, *, h_min=100.0):
    """Build a solver :class:`Region` from an elevation grid + lon/lat axes.

    The rasterio-free core of
    :func:`tsunami.model.bathymetry_raster.region_from_raster`: given the
    bed elevation of a geographic grid (metres, positive up, row 0 =
    southernmost row), apply the land rule (:func:`land_mask`), form the
    water depth and project lon/lat to metres with a
    :class:`GeoRef`.  Pre-exported browser data
    (``tools/export_regions.py``) comes back through exactly this path,
    so the browser's regions are bit-identical to the dev pipeline's.

    Parameters
    ----------
    elevation : array_like, shape (ny, nx)
        Bed elevation [m], positive up; row 0 is the southern row.
        NaN/nodata cells are treated as land (replaced by sea level
        before masking, like the raster pipeline).
    lon : array_like, shape (nx,)
        Pixel-centre longitudes [degrees], strictly increasing.
    lat : array_like, shape (ny,)
        Pixel-centre latitudes [degrees], strictly increasing.
    h_min : float, optional
        Shallow cutoff [m]; see :func:`land_mask`.

    Returns
    -------
    region : Region
        Grid in metres (x east, y north, rows south -> north), water
        depth ``h`` (0 on land) and the ``wet`` mask.  ``Region.h_min``
        holds the cutoff.
    georef : GeoRef
        Lon/lat <-> metres mapping for this grid (origin at its
        south-west node).

    Raises
    ------
    ValueError
        For a non-2-D/short elevation grid, lon/lat axes that do not
        match it or are not strictly increasing (see :func:`land_mask`
        for the ``h_min`` checks).
    """
    elev = np.asarray(elevation, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if elev.ndim != 2 or min(elev.shape) < 2:
        raise ValueError("elevation must be a 2-D array with at least "
                         "two nodes along each axis")
    ny, nx = elev.shape
    if lon.ndim != 1 or lon.size != nx:
        raise ValueError("lon must be a 1-D array matching elevation's "
                         "columns")
    if lat.ndim != 1 or lat.size != ny:
        raise ValueError("lat must be a 1-D array matching elevation's "
                         "rows")
    if not np.all(np.diff(lon) > 0):
        raise ValueError("lon must be strictly increasing")
    if not np.all(np.diff(lat) > 0):
        raise ValueError("lat must be strictly increasing")

    # Nodata -> sea level: excluded by the cutoff rule below, and finite
    # so that downstream smoothing/contouring see a clean field.
    elev = np.nan_to_num(elev, nan=0.0)

    wet = ~land_mask(elev, h_min=h_min)
    h = np.where(wet, -elev, 0.0)

    # Local equirectangular projection to metres, origin at the grid's
    # south-west node.  Uniform spacing; dx != dy in general (and the
    # solver supports that).
    ref_lat = float(0.5 * (lat[0] + lat[-1]))
    georef = GeoRef(lon0=float(lon[0]), lat0=float(lat[0]), ref_lat=ref_lat)
    x, _ = georef.to_xy(lon, np.full_like(lon, ref_lat))
    _, y = georef.to_xy(np.full_like(lat, georef.lon0), lat)

    region = Region(
        x=np.asarray(x, dtype=float),
        y=np.asarray(y, dtype=float),
        h=h,
        wet=wet,
        elevation=elev,
        h_min=float(h_min),
    )
    return region, georef
