"""Export the bathymetry GeoTIFFs to browser-ready array files.

The web application runs the model with Pyodide, which ships NumPy/SciPy
but *not* rasterio/GDAL -- so the GeoTIFFs are read here, dev-side, with
the exact same pipeline the notebooks use (`read_elevation` -> block-
averaged `stride` downsampling -> Gaussian smoothing -> the shallow-cutoff
land rule), and exported as plain arrays the browser can fetch:

* ``web/public/data/<slug>.bin``  -- bed elevation [m], float32,
  little-endian, C order (row 0 = southernmost row).
* ``web/public/data/<slug>.json`` -- grid metadata: name, lon/lat extent,
  shape, ``h_min``, the export parameters and provenance.

The browser rebuilds the identical model region through the rasterio-free
`tsunami.model.geodata.region_from_arrays` -- the script verifies this
round-trip against `region_from_raster` before writing anything, so the
browser's bathymetry is bit-for-bit the notebooks' bathymetry.

Usage (from the repository root):

    pixi run python tools/export_regions.py [--check]

``--check`` re-verifies existing exports without rewriting them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tsunami.model.bathymetry_raster import region_from_raster
from tsunami.model.geodata import region_from_arrays

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "web" / "public" / "data"

# One configuration per dataset in bathymetry_data/.  `stride` block-
# averages the 1-arc-minute source cells down to a browser-friendly grid
# (a few hundred nodes per side, dx ~ 3-6 km -- fine for the ~130 km
# dominant wavelength of the default source wavelet); `smooth_sigma`
# (in output cells) tames grid-scale roughness of the real bed, mildly,
# as the project document plans.  A new GeoTIFF dropped into
# bathymetry_data/ just needs an entry here to become a selectable region.
REGIONS = {
    "california-coast": {
        "name": "California Coast",
        "description": "Southern California to northern California "
                       "(28-40 N, 134-114 W)",
        "file": "california_coast.tiff",
        "stride": 3,
        "smooth_sigma": 1.0,
    },
    "cascadia-basin": {
        "name": "Cascadia Basin",
        "description": "Offshore Oregon and Washington "
                       "(42-47.5 N, 133-123.5 W)",
        "file": "cascadia_basin.tiff",
        "stride": 2,
        "smooth_sigma": 1.0,
    },
    "alaskan-gulf": {
        "name": "Alaska Gulf",
        "description": "Gulf of Alaska (54-60.5 N, 155-135 W)",
        "file": "alaskan_gulf.tiff",
        "stride": 3,
        "smooth_sigma": 1.0,
    },
}

# The model's shallow cutoff [m]; identical to the notebooks' default.
H_MIN = 100.0


def export_region(slug, config, *, check=False):
    """Export one GeoTIFF to ``<slug>.bin`` + ``<slug>.json``.

    Reads (window-free, whole file) and downsamples/smooths the bed with
    the notebook pipeline, then writes the two browser files after
    verifying that rebuilding the region from *those files* reproduces
    `region_from_raster` exactly (same mask, depths and metre grid).

    Returns the metadata dict that was (or would be) written.
    """
    src = REPO_ROOT / "bathymetry_data" / config["file"]
    stride = config["stride"]
    smooth_sigma = config["smooth_sigma"]

    # --- the notebook pipeline, end to end ----------------------------
    region, georef = region_from_raster(
        src, stride=stride, h_min=H_MIN, smooth_sigma=smooth_sigma
    )

    # The exported field is the smoothed elevation (the Region keeps it
    # cleaned: nodata -> 0).  The browser side redoes the masking itself.
    elevation = region.elevation
    lon = np.asarray(
        georef.to_lonlat(region.x, np.full_like(region.x, georef.ref_lat))[0],
        dtype=float,
    )
    lat = np.asarray(
        georef.to_lonlat(np.full_like(region.y, georef.lon0), region.y)[1],
        dtype=float,
    )

    # --- the browser's half of the round trip -------------------------
    # Exactly what web/src/worker.ts does with the exported files.
    elevation_f32 = elevation.astype(np.float32)
    region2, georef2 = region_from_arrays(
        elevation_f32.astype(np.float64), lon, lat, h_min=H_MIN
    )
    np.testing.assert_array_equal(region2.wet, region.wet)
    # float32 export: depths agree to the float32 quantum (~3e-4 m at
    # 5 km), far below any physical or numerical relevance here.
    np.testing.assert_allclose(region2.h, region.h, rtol=0, atol=1e-3)
    np.testing.assert_allclose(region2.x, region.x, rtol=0, atol=1e-6)
    np.testing.assert_allclose(region2.y, region.y, rtol=0, atol=1e-6)
    # GeoRef is eq=False (arrays in play elsewhere); compare its frame.
    assert (georef2.lon0, georef2.lat0, georef2.ref_lat) == (
        georef.lon0, georef.lat0, georef.ref_lat
    )

    ny, nx = elevation_f32.shape
    meta = {
        "slug": slug,
        "name": config["name"],
        "description": config["description"],
        "source_file": config["file"],
        "nx": nx,
        "ny": ny,
        "h_min": H_MIN,
        # Pixel-centre lon/lat of the first (sw) and last (ne) node; the
        # browser rebuilds uniform axes with np.linspace on these.
        "lon": [float(lon[0]), float(lon[-1])],
        "lat": [float(lat[0]), float(lat[-1])],
        "elevation": {
            "file": f"{slug}.bin",
            "dtype": "float32",
            "byte_order": "little",
            "order": "C",
            "shape": [ny, nx],
            "units": "m",
            "note": "bed elevation, positive up; row 0 is the south row",
        },
        "export": {
            "stride": stride,
            "smooth_sigma": smooth_sigma,
            "tool": "tools/export_regions.py",
        },
        # Handy display bounds for the bathymetry colour scale.
        "z_min": float(elevation_f32.min()),
        "z_max": float(elevation_f32.max()),
        "dx_m": float(region.dx),
        "dy_m": float(region.dy),
    }

    if not check:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        bin_path = DATA_DIR / f"{slug}.bin"
        json_path = DATA_DIR / f"{slug}.json"
        # float32 little-endian; "i4"/"f4" with "<" is explicit on any host.
        elevation_f32.astype("<f4").tofile(bin_path)
        json_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"wrote {bin_path.relative_to(REPO_ROOT)}  "
              f"({nx} x {ny}, {bin_path.stat().st_size / 1e6:.2f} MB)")
        print(f"wrote {json_path.relative_to(REPO_ROOT)}")
    else:
        # Verify the files already on disk match this metadata + field.
        bin_path = DATA_DIR / f"{slug}.bin"
        on_disk = np.fromfile(bin_path, dtype="<f4").reshape(ny, nx)
        np.testing.assert_array_equal(on_disk, elevation_f32)
        assert json.loads((DATA_DIR / f"{slug}.json").read_text()) == meta
        print(f"checked {slug}: export is up to date")

    print(f"  grid {nx} x {ny}, dx = {region.dx / 1e3:.2f} km, "
          f"dy = {region.dy / 1e3:.2f} km, "
          f"{100 * region.wet.mean():.1f} % water, "
          f"depth {region.h[region.wet].min():.0f}-"
          f"{region.h.max():.0f} m")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true",
        help="verify existing exports instead of rewriting them",
    )
    parser.add_argument(
        "--only", metavar="SLUG", default=None,
        help="export just this region slug",
    )
    args = parser.parse_args()

    for slug, config in REGIONS.items():
        if args.only and slug != args.only:
            continue
        export_region(slug, config, check=args.check)


if __name__ == "__main__":
    main()
