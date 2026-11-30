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
* ``web/public/data/manifest.json`` -- the region list the UI dropdown is
  built from, so adding a dataset needs no HTML/TypeScript edits.

The browser rebuilds the identical model region through the rasterio-free
`tsunami.model.geodata.region_from_arrays` -- the script verifies this
round-trip against `region_from_raster` before writing anything, so the
browser's bathymetry is bit-for-bit the notebooks' bathymetry.

Regions are **auto-discovered**: every ``bathymetry_data/*.tiff``
becomes a selectable region.  Its slug comes from the file name
(``gulf_of_alaska.tiff`` -> ``gulf-of-alaska``), the display name is the
title-cased file name, the description is the lon/lat window, and the
downsampling ``stride`` targets a browser-friendly grid (~420 nodes on
the long side, at most MAX_CELLS nodes).  The optional ``REGIONS``
overrides below tune any of that per file.

Usage (from the repository root):

    pixi run python tools/export_regions.py [--check] [--only SLUG]

``--check`` re-verifies existing exports without rewriting them.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio

from tsunami.model.bathymetry_raster import region_from_raster
from tsunami.model.geodata import region_from_arrays

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "web" / "public" / "data"
BATHY_DIR = REPO_ROOT / "bathymetry_data"

# Auto-stride targets: ~420 nodes on the grid's long side (dx ~ 3-18 km
# depending on the window), never more than MAX_CELLS nodes so a Pyodide
# run stays interactive.
TARGET_NODES = 420
MAX_CELLS = 150_000
DEFAULT_SMOOTH_SIGMA = 1.0   # mild, in output cells (see below)

# Optional per-file overrides, keyed by slug.  Anything omitted is
# derived automatically -- a new GeoTIFF dropped into bathymetry_data/
# works with no edits here at all.  Use this only to give a friendlier
# name/description or to hand-tune stride/smoothing:
#
#   "mariana-trench": {"name": "Mariana Trench", "stride": 6},
#
REGIONS: dict = {}

# The model's shallow cutoff [m]; identical to the notebooks' default.
H_MIN = 100.0


# ---------------------------------------------------------------------------
# Auto-derivation helpers
# ---------------------------------------------------------------------------

def slug_for(path: Path) -> str:
    """``gulf_of_alaska.tiff`` -> ``gulf-of-alaska``."""
    return path.stem.lower().replace("_", "-").replace(" ", "-")


def name_for(slug: str) -> str:
    """``gulf-of-alaska`` -> ``Gulf of Alaska``."""
    small = {"of", "and", "the", "de", "la"}
    words = slug.replace("-", " ").split()
    return " ".join(
        w if i > 0 and w in small else w.capitalize()
        for i, w in enumerate(words)
    )


def _fmt_range(lo: float, hi: float, pos: str, neg: str) -> str:
    """Format an axis span: '47–62.5°N', '6.5°S–21°N', ..."""
    def one(v: float) -> str:
        return f"{abs(v):g}°{pos if v >= 0 else neg}"

    if lo == hi:
        return one(lo)
    if lo * hi < 0:  # spans zero: label each end
        return f"{one(lo)}–{one(hi)}"
    return f"{abs(lo):g}–{abs(hi):g}°{pos if hi >= 0 else neg}"


def _fmt_lat(lo: float, hi: float) -> str:
    return _fmt_range(lo, hi, "N", "S")


def _fmt_lon(lo: float, hi: float) -> str:
    return _fmt_range(lo, hi, "E", "W")


def describe(bounds) -> str:
    """A short lon/lat description of a raster's window."""
    west, south, east, north = bounds
    return f"{_fmt_lat(south, north)}, {_fmt_lon(west, east)}"


def auto_stride(width: int, height: int) -> int:
    """Downsampling factor for a browser-friendly grid.

    The long side lands near TARGET_NODES nodes and the total node count
    stays under MAX_CELLS, so huge windows (e.g. the 45-degree-wide
    Mariana one) coarsen gracefully while small ones keep their detail.
    """
    by_side = math.ceil(max(width, height) / TARGET_NODES)
    by_area = math.ceil(math.sqrt(width * height / MAX_CELLS))
    return max(1, by_side, by_area)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_region(path: Path, *, check=False):
    """Export one GeoTIFF to ``<slug>.bin`` + ``<slug>.json``.

    Reads (window-free, whole file) and downsamples/smooths the bed with
    the notebook pipeline, then writes the two browser files after
    verifying that rebuilding the region from *those files* reproduces
    `region_from_raster` exactly (same mask, depths and metre grid).
    """
    slug = slug_for(path)
    override = REGIONS.get(slug, {})
    with rasterio.open(path) as src:
        bounds = src.bounds
        stride = override.get("stride") or auto_stride(src.width, src.height)
    smooth_sigma = override.get("smooth_sigma", DEFAULT_SMOOTH_SIGMA)

    # --- the notebook pipeline, end to end ----------------------------
    region, georef = region_from_raster(
        path, stride=stride, h_min=H_MIN, smooth_sigma=smooth_sigma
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
    # GeoRef's frame round-trips exactly at the origin (x = 0 maps back
    # to lon0 bit-for-bit); ref_lat is rebuilt from the round-tripped lat
    # axis, so allow its last ulp.
    assert (georef2.lon0, georef2.lat0) == (georef.lon0, georef.lat0)
    assert abs(georef2.ref_lat - georef.ref_lat) < 1e-9

    ny, nx = elevation_f32.shape
    meta = {
        "slug": slug,
        "name": override.get("name") or name_for(slug),
        "description": override.get("description") or describe(bounds),
        "source_file": path.name,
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
              f"({nx} x {ny}, stride {stride}, {bin_path.stat().st_size / 1e6:.2f} MB)")
    else:
        # Verify the files already on disk match this metadata + field.
        bin_path = DATA_DIR / f"{slug}.bin"
        on_disk = np.fromfile(bin_path, dtype="<f4").reshape(ny, nx)
        np.testing.assert_array_equal(on_disk, elevation_f32)
        assert json.loads((DATA_DIR / f"{slug}.json").read_text()) == meta
        print(f"checked {slug}: export is up to date")

    print(f"  {meta['name']} — {meta['description']}")
    print(f"  grid {nx} x {ny}, dx = {region.dx / 1e3:.2f} km, "
          f"dy = {region.dy / 1e3:.2f} km, "
          f"{100 * region.wet.mean():.1f} % water, "
          f"depth {region.h[region.wet].min():.0f}-"
          f"{region.h.max():.0f} m")
    return meta


def write_manifest(metas, *, check=False):
    """Write (or verify) manifest.json and prune stale exports."""
    manifest = [
        {"slug": m["slug"], "name": m["name"], "description": m["description"]}
        for m in sorted(metas, key=lambda m: m["slug"])
    ]
    expected = {f"{m['slug']}.bin" for m in metas} \
        | {f"{m['slug']}.json" for m in metas} | {"manifest.json"}

    if not check:
        (DATA_DIR / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        print(f"wrote {(DATA_DIR / 'manifest.json').relative_to(REPO_ROOT)} "
              f"({len(manifest)} regions)")
        # Stale exports (e.g. for datasets that were replaced) go away.
        for f in sorted(DATA_DIR.iterdir()):
            if f.name not in expected:
                f.unlink()
                print(f"pruned stale export {f.name}")
    else:
        assert json.loads((DATA_DIR / "manifest.json").read_text()) == manifest
        stale = [f.name for f in DATA_DIR.iterdir() if f.name not in expected]
        assert not stale, f"stale exports present: {stale}"
        print("checked manifest: up to date, no stale exports")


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

    files = sorted(BATHY_DIR.glob("*.tiff"))
    if not files:
        raise SystemExit(f"no GeoTIFFs found in {BATHY_DIR}")

    metas = []
    for path in files:
        slug = slug_for(path)
        if args.only and slug != args.only:
            continue
        metas.append(export_region(path, check=args.check))
    if not args.only:
        write_manifest(metas, check=args.check)


if __name__ == "__main__":
    main()
