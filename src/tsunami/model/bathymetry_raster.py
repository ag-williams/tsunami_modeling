r"""Load real bathymetry rasters into the model's :class:`Region`.

The three dataset files in ``bathymetry_data/`` (``california_coast.tiff``,
``alaskan_gulf.tiff``, ``cascadia_basin.tiff``) are elevation grids on a
geographic (lon/lat, EPSG:4326) grid: bed elevation in metres, positive
up (land above sea level, ocean floor below), one arc-minute cells.  This
module turns *any* such GeoTIFF into the same :class:`Region` the solver
and scenario code already consume, so real and modelled regions are
interchangeable -- and it is written for all of those files, not just one.

Pipeline (each step is a small, testable function):

1. :func:`read_elevation` -- GeoTIFF -> elevation [m] + lon/lat axes,
   optional geographic window and integer ``stride`` downsampling
   (block-averaged via GDAL).  Nodata / non-finite cells come back as NaN.
2. :func:`land_mask` -- the model's land mask: ``land = NOT (elevation <
   -h_min)``, i.e. everything at or above the linear model's shallow
   cutoff (and any nodata) is land.  This is exactly the rule used by
   :func:`tsunami.model.bathymetry2d.modeled_region`, so the "coastline"
   of a real region is the same reflecting boundary
   (d eta/dn = 0 across the closed water/land faces).
3. :func:`region_from_raster` -- composes the two, optionally smooths the
   bed (real grids are rough; the project document plans for it), and
   projects lon/lat to metres with a local equirectangular map, returning
   the :class:`Region` plus a :class:`GeoRef` for placing sources in
   lon/lat.

Projection note: the solver assumes a flat Cartesian domain, so a local
equirectangular projection about the window's mid-latitude is used
(``x`` east, ``y`` north, in metres, uniform spacing, ``dx != dy`` in
general).  Its length distortion grows away from that reference latitude
(few percent across a 12-degree window) -- fine for propagation studies,
but it is a documented approximation, not a geodetic projection.

Dependencies: ``rasterio`` (GeoTIFF I/O) and ``scipy`` (smoothing).  No
plotting or file output, like the rest of the modelling code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter

from .bathymetry2d import Region

__all__ = ["EARTH_RADIUS", "GeoRef", "land_mask", "read_elevation",
           "region_from_raster"]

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


def read_elevation(path, *, window=None, stride=1):
    """Read a geographic elevation GeoTIFF as (elevation, lon, lat).

    Parameters
    ----------
    path : str or path-like
        GeoTIFF file with a geographic (lon/lat) CRS and an axis-aligned
        transform, bed elevation in metres, positive up.
    window : (float, float, float, float), optional
        ``(lon_min, lon_max, lat_min, lat_max)`` subset [degrees]; the
        default reads the whole file.  Edges are clipped to the file.
    stride : int, optional
        Downsampling factor (``>= 1``): each output cell is the **mean**
        of the corresponding ``stride x stride`` block of input cells
        (GDAL average resampling), so coarse grids stay anti-aliased.

    Returns
    -------
    elevation : numpy.ndarray, shape (ny, nx)
        Bed elevation [m], positive up.  Nodata and non-finite cells are
        NaN.  Row 0 is the *southern* row (the file's rows are flipped),
        so latitude increases with the row index, like the model's y.
    lon, lat : numpy.ndarray, shape (nx,), (ny,)
        Pixel-centre coordinates [degrees], increasing.

    Raises
    ------
    FileNotFoundError, rasterio errors
        Propagated from the reader for missing/corrupt files.
    ValueError
        For a missing/non-geographic CRS, a rotated transform, a bad
        window (outside the file, or inverted), ``stride < 1``, or a file
        with fewer than one cell.
    """
    if int(stride) < 1:
        raise ValueError("stride must be at least 1")
    stride = int(stride)

    with rasterio.open(path) as src:
        if src.crs is None or not src.crs.is_geographic:
            raise ValueError(
                f"{path}: expected a geographic (lon/lat) raster, got CRS "
                f"{src.crs!s}"
            )
        t = src.transform
        if t.b != 0.0 or t.d != 0.0:
            raise ValueError(f"{path}: rotated/sheared transforms are not "
                             "supported")
        west, north = t.c, t.f
        dlon, dlat = t.a, -t.e          # cell size in degrees (both > 0)

        # ---- pick the row/col range for the window ---------------------
        if window is None:
            col0, row0 = 0, 0
            w, h = src.width, src.height
        else:
            lon_min, lon_max, lat_min, lat_max = map(float, window)
            if not (lon_min < lon_max and lat_min < lat_max):
                raise ValueError("window must be (lon_min, lon_max, "
                                 "lat_min, lat_max) with min < max")
            col0 = int(np.floor((lon_min - west) / dlon))
            col1 = int(np.ceil((lon_max - west) / dlon))
            row0 = int(np.floor((north - lat_max) / dlat))
            row1 = int(np.ceil((north - lat_min) / dlat))
            # clip to the file
            col0, row0 = max(col0, 0), max(row0, 0)
            col1, row1 = min(col1, src.width), min(row1, src.height)
            w, h = col1 - col0, row1 - row0
            if w < 1 or h < 1:
                raise ValueError(f"window {window} lies outside {path}")

        # ---- read, averaging stride x stride blocks --------------------
        out_w = max(1, int(round(w / stride)))
        out_h = max(1, int(round(h / stride)))
        data = src.read(
            1,
            window=Window(col0, row0, w, h),
            out_shape=(out_h, out_w),
            resampling=Resampling.average,
        ).astype(np.float64)
        nodata = src.nodata

    # Nodata (and any non-finite value) -> NaN.  NaN means "unknown" and
    # is treated as land by `land_mask`.
    if nodata is not None and np.isfinite(nodata):
        data = np.where(data == nodata, np.nan, data)
    data = np.where(np.isfinite(data), data, np.nan)

    # Pixel centres of the (possibly downsampled) output grid, then flip
    # rows so latitude increases with the row index.
    xs = west + (col0 + (np.arange(out_w) + 0.5) * (w / out_w)) * dlon
    ys = north - (row0 + (np.arange(out_h) + 0.5) * (h / out_h)) * dlat
    return data[::-1, :], xs, ys[::-1]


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


def region_from_raster(path, *, window=None, stride=1, h_min=100.0,
                       smooth_sigma=0.0):
    """Build a solver :class:`Region` from a bathymetry GeoTIFF.

    Reads (and optionally windows/downsamples) the elevation, optionally
    smooths the bed with a Gaussian of ``smooth_sigma`` output cells
    (real grids are rough; smooth it to keep the wave field clean -- the
    mask and depths are taken from the *smoothed* field so they stay
    consistent), applies :func:`land_mask`, and projects to metres.

    Parameters
    ----------
    path : str or path-like
        Elevation GeoTIFF (see :func:`read_elevation`).
    window, stride : optional
        Passed to :func:`read_elevation`.
    h_min : float, optional
        Shallow cutoff [m]; see :func:`land_mask`.
    smooth_sigma : float, optional
        Gaussian smoothing width in *output cells* (``>= 0``); 0 leaves
        the data untouched.  NaN/nodata cells are filled with sea level
        before smoothing (and stay land afterwards).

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
        Propagated from :func:`read_elevation` / :func:`land_mask`, or
        for ``smooth_sigma < 0``.
    """
    if smooth_sigma < 0:
        raise ValueError("smooth_sigma must be non-negative")

    elevation, lon, lat = read_elevation(path, window=window, stride=stride)
    # Nodata -> sea level: excluded by the cutoff rule below, and finite
    # so that smoothing and contouring see a clean field.
    elevation = np.nan_to_num(elevation, nan=0.0)
    if smooth_sigma > 0.0:
        elevation = gaussian_filter(elevation, sigma=float(smooth_sigma))

    wet = ~land_mask(elevation, h_min=h_min)
    h = np.where(wet, -elevation, 0.0)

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
        elevation=elevation,
        h_min=float(h_min),
    )
    return region, georef
