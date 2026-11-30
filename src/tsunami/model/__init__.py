"""Wave-model code, kept separate from any UI code (project requirement).

Public API re-exports for convenience:

* :func:`run_ctcs`, :func:`run_ctcs2d` -- the 1-D / 2-D CTCS solvers
* :func:`cfl_dt`, :func:`cfl_dt2d` -- stable time-step helpers
* :func:`flux_divergence`, :func:`flux_divergence2d` -- the discrete
  operator L(eta) (useful for diagnostics and tests)
* :func:`discrete_energy`, :func:`discrete_energy2d` -- exactly
  conserved wave energy (a sharp solver diagnostic)
* :func:`standing_wave`, :func:`traveling_gaussian`,
  :func:`sloping_beach_mode`, :func:`standing_wave_2d` -- analytical
  benchmark solutions
* :func:`constant_depth`, :func:`sloping_beach` -- 1-D bathymetry
  profiles; :func:`modeled_region`, :func:`shoreline` -- the Phase 3
  modelled region (2-D bathymetry + land mask)
* :func:`read_elevation`, :func:`land_mask`, :func:`region_from_raster`,
  :func:`region_from_arrays` -- real bathymetry grids -> the same Region
  (Phase 4; the GeoTIFF reader is dev-side, the array path also runs in
  the browser)
* :func:`seismic_source`, :func:`sponge_layer`, :func:`run_region` -- the
  scenario (source, absorbing layer, region run)
* :func:`straight_cable`, :func:`strain_from_ssh`, :func:`cable_trace`,
  :func:`fk_spectrum`, :func:`spectrogram` -- the Phase 5 instrument
  layer (fibre-optic cable strain and DAS spectra)
"""

from .solver1d import (
    GRAVITY,
    NEUMANN,
    PERIODIC,
    cfl_dt,
    discrete_energy,
    flux_divergence,
    run_ctcs,
)
from .solver2d import cfl_dt2d, discrete_energy2d, flux_divergence2d, run_ctcs2d
from .analytics1d import sloping_beach_mode, standing_wave, traveling_gaussian
from .analytics2d import standing_wave_2d, standing_wave_2d_period
from .bathymetry1d import constant_depth, sloping_beach
from .bathymetry2d import COAST_WAVELENGTH, COAST_WOBBLE, COAST_X, Region
from .bathymetry2d import modeled_region, shoreline
from .geodata import GeoRef, land_mask, region_from_arrays
from .instruments import (
    LAME_LAMBDA,
    LAME_MU,
    POISSON_RATIO,
    SEAWATER_DENSITY,
    SEGMENT_LENGTH,
    YOUNGS_MODULUS,
    Cable,
    CableTrace,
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
from .scenario import (
    DEFAULTS,
    SPONGE_EDGES,
    RunResult,
    seismic_source,
    run_modeled_region,
    run_region,
    sponge_layer,
)

__all__ = [
    "GRAVITY",
    "NEUMANN",
    "PERIODIC",
    "cfl_dt",
    "discrete_energy",
    "flux_divergence",
    "run_ctcs",
    "cfl_dt2d",
    "discrete_energy2d",
    "flux_divergence2d",
    "run_ctcs2d",
    "sloping_beach_mode",
    "standing_wave",
    "traveling_gaussian",
    "standing_wave_2d",
    "standing_wave_2d_period",
    "constant_depth",
    "sloping_beach",
    "COAST_X",
    "COAST_WOBBLE",
    "COAST_WAVELENGTH",
    "Region",
    "modeled_region",
    "shoreline",
    "GeoRef",
    "land_mask",
    "read_elevation",
    "region_from_raster",
    "region_from_arrays",
    "RunResult",
    "DEFAULTS",
    "SPONGE_EDGES",
    "seismic_source",
    "run_region",
    "run_modeled_region",
    "sponge_layer",
    "SEAWATER_DENSITY",
    "LAME_LAMBDA",
    "LAME_MU",
    "POISSON_RATIO",
    "YOUNGS_MODULUS",
    "SEGMENT_LENGTH",
    "Cable",
    "CableTrace",
    "cable_segment",
    "cable_trace",
    "fk_spectrum",
    "propagation_angle",
    "resample_trace",
    "seismic_strain_k",
    "spectrogram",
    "strain_from_ssh",
    "straight_cable",
    "travel_time",
]


def __getattr__(name):
    """Lazily expose the rasterio-backed GeoTIFF loader (PEP 562).

    ``tsunami.model.bathymetry_raster`` needs rasterio, which the browser
    (Pyodide) does not ship.  Importing it on first *access* instead of
    at package-import time keeps ``import tsunami.model`` -- and every
    rasterio-free member below it -- working everywhere, while
    ``read_elevation`` / ``region_from_raster`` stay available in the dev
    environment with no change at the call sites.
    """
    if name in ("read_elevation", "region_from_raster"):
        from . import bathymetry_raster
        return getattr(bathymetry_raster, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
