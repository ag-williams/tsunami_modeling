"""Browser simulation bridge: orchestrates the model for the web UI.

This is *application* code, not modeling code: it glues the standalone
:mod:`tsunami.model` package to the UI's Web Worker (see
``web/src/worker.ts``).  Everything scientific happens in the modeling
modules; this file only

* builds a :class:`~tsunami.model.bathymetry2d.Region` from the
  pre-exported bathymetry arrays (``tools/export_regions.py``),
* runs one scenario (source + cable + absorbing edges) and packages the
  saved wave frames and the cable's strain record,
* predicts the coastal landfall time from the cable record and the
  depth-derived time-to-coast map (``tsunami.model.forecast``), and
  scores that prediction against the simulated coastal arrival -- kept
  strictly separate so the truth can never feed the forecast,
* computes the two DAS views on demand: the point spectrogram and the
  cable-wide f-k spectrum (the record is collected once; any analysis
  afterwards is just a slice -- no re-running).

It runs under Pyodide (NumPy + SciPy) exactly as it runs under CPython,
so it can be exercised by the Node smoke test (``web/scripts/smoke.mjs``)
and kept honest without a browser.

Data shapes crossing the JS boundary are always **flat** NumPy arrays
plus explicit dimensions (JS typed arrays are 1-D buffers), and inputs
arrive as JsProxies of typed arrays (converted with ``.to_py()``).
"""

from __future__ import annotations

import numpy as np

from tsunami.model.forecast import (
    coast_cells,
    coast_targets,
    coast_travel_time,
    landfall_prediction,
    pick_arrival,
)
from tsunami.model.geodata import region_from_arrays
from tsunami.model.instruments import (
    GRAVITY,
    cable_segment,
    fk_spectrum,
    propagation_angle,
    resample_trace,
    seismic_strain_k,
    spectrogram,
    strain_from_ssh,
    straight_cable,
)
from tsunami.model.scenario import run_region
from tsunami.model.solver2d import cfl_dt2d

# ---------------------------------------------------------------------------
# Scenario constants (SI).  These mirror the notebooks' Phase 4/5 set-up
# so the browser run reproduces them; the UI exposes the ones the spec
# asks for (initial height) and keeps the rest fixed.
# ---------------------------------------------------------------------------
SOURCE_SIGMA = 30e3        # source wavelet radius [m] (notebook default)
CFL = 0.9                  # CFL safety factor -> dt = cfl * dx dy limit
T_END = 5 * 3600.0         # simulated duration [s] (the notebooks'
                           # Phase 4/5 set-ups run 4 h; the UI runs 5 h)
TARGET_FRAMES = 150        # saved wave frames for playback
PROGRESS_EVERY = 50        # on_step cadence for progress reports
SPECTROGRAM_WINDOW_S = 2000.0   # STFT window [s] (notebook default)
SPECTROGRAM_OVERLAP = 0.5       # STFT segment overlap

# Absorbing-layer geometry.  NOT scenario.DEFAULTS (40 km): that default
# is tuned for the 200 km Phase 3 modelled box and is far too narrow for
# these 650-1500 km regions.  The damping ramp must span a good part of
# a wavelength (~130 km for the 30 km wavelet) or waves reflect off the
# sponge onset almost as strongly as off a wall -- measured on the
# Cascadia export: late-time return 66% of peak at 40 km vs 1.5% at
# 150 km.  Matches notebook 04's set-up exactly.
SPONGE_WIDTH = 150e3       # width of the damping ramp [m]
SPONGE_STRENGTH = 0.15     # max damping per step, in [0, 1)
SPONGE_EDGES = ("left", "right", "bottom", "top")  # interior coastline


def scenario_kwargs():
    """The run_region keyword overrides used for every browser run.

    Collected in one place so the tests can verify the *actual*
    scenario configuration (see tests/test_boundary_absorption.py).
    """
    return {
        "source_sigma": SOURCE_SIGMA,
        "absorb": True,
        "sponge_width": SPONGE_WIDTH,
        "sponge_strength": SPONGE_STRENGTH,
        "edges": SPONGE_EDGES,
        "cfl": CFL,
        "t_end": T_END,
    }

# Per-region model state: slug -> {"region", "georef", ...}.
_REGIONS = {}
# Last run's artifacts (cable record needed for the DAS views).
_RUN = {}


def _coast_info(slug, region):
    """Shoreline cell indices and the eikonal field, cached per region.

    ``T_coast`` is a property of the bathymetry alone (fast marching of
    ``|grad T| = 1 / sqrt(g h)`` from the shore), so it is computed at
    most once per region no matter how many scenarios are run.
    """
    cache = _REGIONS[slug]
    if "coast_rows" not in cache:
        rows, cols = np.nonzero(coast_cells(region))
        cache["coast_rows"], cache["coast_cols"] = rows, cols
        cache["t_coast"] = coast_travel_time(region)
    return cache["coast_rows"], cache["coast_cols"], cache["t_coast"]


# ---------------------------------------------------------------------------
# Small helpers for the JS boundary
# ---------------------------------------------------------------------------

def _to_numpy(value, dtype=np.float64):
    """Convert a JS typed-array proxy (or anything array-like) to ndarray.

    Under Pyodide, typed arrays passed into Python arrive as JsProxy and
    need ``.to_py()`` -> memoryview before NumPy sees them; under CPython
    the input is already array-like.  Both land here.
    """
    if hasattr(value, "to_py"):
        value = value.to_py()
    return np.asarray(value, dtype=dtype)


def _flat(array):
    """C-order flattened float64 copy, for a 1-D JS typed array."""
    return np.ascontiguousarray(array, dtype=np.float64).ravel()


def _require_run():
    if not _RUN:
        raise RuntimeError("run a simulation first")


def _require_cable():
    _require_run()
    if _RUN["cable"] is None:
        raise RuntimeError("draw a fibre-optic cable and run again")


# ---------------------------------------------------------------------------
# Region loading
# ---------------------------------------------------------------------------

def load_region(slug, elevation, nx, ny, lon0, lon1, lat0, lat1,
                h_min=100.0):
    """Build (and cache) the model region for one dataset.

    ``elevation`` is the exported float32 field (row 0 = south), shaped
    (ny, nx); the lon/lat axes are rebuilt as uniform linspace on the
    exported endpoints -- exactly what ``tools/export_regions.py``
    verifies against the GeoTIFF pipeline.

    Returns display metadata for the map (water fraction and elevation
    bounds), as a flat dict of scalars.
    """
    nx, ny = int(nx), int(ny)
    elev = _to_numpy(elevation, np.float32).reshape(ny, nx)
    lon = np.linspace(float(lon0), float(lon1), nx)
    lat = np.linspace(float(lat0), float(lat1), ny)
    region, georef = region_from_arrays(elev, lon, lat, h_min=float(h_min))
    _REGIONS[slug] = {"region": region, "georef": georef}
    return {
        "slug": slug,
        "nx": nx,
        "ny": ny,
        "water_fraction": float(region.wet.mean()),
        "z_min": float(elev.min()),
        "z_max": float(elev.max()),
    }


def get_time_to_coast(slug):
    """The depth-derived time-to-coast map ``T_coast`` [s], for display.

    A property of the bathymetry alone -- the eikonal solve
    ``|grad T| = 1 / sqrt(g h)`` from the shore (see
    :mod:`tsunami.model.forecast`) -- and *exactly* the field the
    landfall prediction consumes.  Exposed as a map layer so the user
    can see what the prediction is based on.  Land is ``inf``.

    Returns a flat ``values`` array (ny * nx, row 0 = south) plus the
    grid shape and the largest finite travel time ``t_max`` [s].
    """
    if slug not in _REGIONS:
        raise RuntimeError(f"region {slug!r} is not loaded")
    region = _REGIONS[slug]["region"]
    _, _, t_coast = _coast_info(slug, region)
    values = np.ascontiguousarray(t_coast, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    return {
        "values": values,
        "nx": int(region.nx),
        "ny": int(region.ny),
        "t_max": float(finite.max()) if finite.size else 0.0,
    }


# ---------------------------------------------------------------------------
# Scenario run
# ---------------------------------------------------------------------------

def run_scenario(slug, height, source_lon, source_lat,
                 cable_ends=None, progress=None):
    """Run one tsunami scenario and return frames + cable strain record.

    Parameters
    ----------
    slug : str
        Region previously passed to :func:`load_region`.
    height : float
        Initial tsunami height [m] (peak of the zero-mean wavelet).
    source_lon, source_lat : float
        Source centre [degrees] (must lie in the modelled water).
    cable_ends : [[lon, lat], [lon, lat]] or None
        Straight fibre-optic cable endpoints [degrees]; ``None`` runs
        without a cable (no DAS record).
    progress : callable, optional
        ``progress(fraction)`` during the time stepping (JS function
        proxied into Python under Pyodide).

    Returns
    -------
    dict
        ``times`` (n_saved), ``frames`` (n_saved * ny * nx, float32 flat),
        ``shape`` = [n_saved, ny, nx], ``dt``, ``n_steps``, ``wave_max``,
        ``cable`` (flat node arrays) or ``None``, and with a cable also
        ``warning`` (the landfall prediction from the cable record and
        depth -- no coastal output enters it) and ``validation`` (the
        true coastal arrival, kept separate so it can only score the
        prediction).
    """
    if slug not in _REGIONS:
        raise RuntimeError(f"region {slug!r} is not loaded")
    region = _REGIONS[slug]["region"]
    georef = _REGIONS[slug]["georef"]

    source_x, source_y = georef.to_xy(float(source_lon), float(source_lat))
    # Needed by get_fk (expected f-k locus: direction radial from source).
    _RUN["source_xy"] = (float(source_x), float(source_y))

    # -- the fibre-optic cable (optional) --------------------------------
    cable = None
    if cable_ends is not None:
        ends = _to_numpy(cable_ends, np.float64).reshape(2, 2)
        ex, ey = georef.to_xy(ends[:, 0], ends[:, 1])
        # straight_cable raises if the route has < 2 water nodes; the
        # message is surfaced to the UI as-is.
        cable = straight_cable(region, (float(ex[0]), float(ey[0])),
                               (float(ex[1]), float(ey[1])))

    # -- run, collecting cable samples every step ------------------------
    dt = cfl_dt2d(region.h, region.dx, region.dy, CFL)
    n_steps = max(1, int(round(float(T_END) / dt)))
    save_every = max(1, int(round(n_steps / TARGET_FRAMES)))
    samples = []
    coast_samples = []
    if cable is not None:
        # The coastal record is collected strictly for *validation* of
        # the cable-based prediction below -- it is never an input to it.
        coast_rows, coast_cols, _ = _coast_info(slug, region)

    def on_step(n, eta):
        if cable is not None:
            samples.append(eta[cable.rows, cable.cols])
            coast_samples.append(eta[coast_rows, coast_cols])
        if progress is not None and n % PROGRESS_EVERY == 0:
            progress(min(1.0, n / n_steps))

    result = run_region(
        region,
        amplitude=float(height),
        source_x=float(source_x),
        source_y=float(source_y),
        **scenario_kwargs(),
        save_every=save_every,
        on_step=on_step,
    )
    if progress is not None:
        progress(1.0)

    # Playback frames: float32 flat (n_saved, ny, nx) in C order.
    frames = np.ascontiguousarray(result.eta, dtype=np.float32)
    wave_max = float(np.max(np.abs(frames))) if frames.size else 0.0

    # -- the cable's DAS record -----------------------------------------
    cable_out = None
    warning = validation = None
    if cable is not None:
        ssh = np.asarray(samples)                      # (nt, nu)
        theta = propagation_angle(cable, (float(source_x), float(source_y)))
        k = seismic_strain_k(SOURCE_SIGMA)
        strain = strain_from_ssh(ssh, cable.h, theta, k)
        lon, lat = georef.to_lonlat(cable.x, cable.y)
        cable_out = {
            "n": cable.n,
            "x": _flat(cable.x),
            "y": _flat(cable.y),
            "u": _flat(cable.u),
            "h": _flat(cable.h),
            "lon": _flat(lon),
            "lat": _flat(lat),
        }
        _RUN["cable"] = cable
        _RUN["strain"] = strain                       # (nt, nu)
        _RUN["dt"] = float(result.dt)
        warning, validation = _landfall_outlook(
            slug, region, cable, strain, float(result.dt),
            np.asarray(coast_samples), coast_rows, coast_cols)
    else:
        _RUN["cable"] = None
        _RUN["strain"] = None
        _RUN["dt"] = float(result.dt)

    return {
        "times": _flat(result.times),
        "frames": frames.ravel(),
        "shape": [int(result.eta.shape[0]), int(region.ny), int(region.nx)],
        "dt": float(result.dt),
        "n_steps": int(result.n_steps),
        "wave_max": wave_max,
        "cable": cable_out,
        "warning": warning,
        "validation": validation,
    }


# ---------------------------------------------------------------------------
# Cable-based landfall prediction (and its validation, kept separate)
# ---------------------------------------------------------------------------

def _landfall_outlook(slug, region, cable, strain, dt,
                      coast_eta, coast_rows, coast_cols):
    """Predicted landfall from the cable record + depth, then its score.

    The *prediction* consumes only ``strain`` (the DAS record) and
    ``T_coast`` (bathymetry through the eikonal solve): envelope-peak
    arrival at each node plus that node's travel time to shore,
    ``t_pred,i = t_arrival,i + T_coast,i``.  The coastal record
    ``coast_eta`` enters **only** the validation below -- it is never an
    argument of :func:`~tsunami.model.forecast.landfall_prediction`, so
    the truth cannot leak into the forecast.

    Returns ``(warning, validation)`` flat dicts for the JS boundary.
    """
    _, _, t_coast = _coast_info(slug, region)
    t_nodes = t_coast[cable.rows, cable.cols]

    # -- prediction: cable record + depth only --------------------------
    arrival, valid = pick_arrival(strain, dt)
    usable = valid & np.isfinite(t_nodes)
    t_pred = np.where(usable, arrival + t_nodes, np.nan)
    if np.any(usable):
        pred = landfall_prediction(arrival, t_nodes, valid=valid)
        earliest = float(pred["earliest"])
        node = int(pred["node"])
        spread_std = float(pred["spread_std"])
        spread_range = float(pred["spread_range"])
    else:  # nothing usable (flat record / too-short run): no forecast
        earliest = spread_std = spread_range = float("nan")
        node = -1

    # -- validation: the truth, computed separately and only here -------
    coast_arrival, coast_valid = pick_arrival(coast_eta, dt)
    t_true = (float(np.min(coast_arrival[coast_valid]))
              if np.any(coast_valid) else float("nan"))
    error_global = np.where(usable, t_pred - t_true, np.nan)

    # Each node predicts its own nearest shore point (the end of its
    # steepest-descent path on T_coast): score against that cell's true
    # arrival as well as against the global first landfall.
    coast_index = np.full((region.ny, region.nx), -1, dtype=int)
    coast_index[coast_rows, coast_cols] = np.arange(coast_rows.size)
    tr, tc = coast_targets(t_coast, cable.rows, cable.cols)
    target = coast_index[tr, tc]
    target_safe = np.clip(target, 0, None)
    target_ok = usable & (target >= 0) & coast_valid[target_safe]
    t_true_target = np.full(cable.n, np.nan)
    t_true_target[target_ok] = coast_arrival[target_safe[target_ok]]
    error_target = np.where(target_ok, t_pred - t_true_target, np.nan)

    warning = {
        "t_arr": _flat(arrival),
        "t_coast": _flat(t_nodes),
        "t_pred": _flat(t_pred),
        "valid": _flat(usable),
        "earliest": earliest,
        "node": node,
        "spread_std": spread_std,
        "spread_range": spread_range,
        "n_valid": int(np.count_nonzero(usable)),
        "n_nodes": int(cable.n),
    }
    validation = {
        "t_true_landfall": t_true,
        "error_target": _flat(error_target),
        "error_global": _flat(error_global),
        "coast_arrival": _flat(coast_arrival),
        "coast_valid": _flat(coast_valid),
        "n_coast": int(coast_rows.size),
    }
    return warning, validation


# ---------------------------------------------------------------------------
# DAS views (computed on demand from the collected record)
# ---------------------------------------------------------------------------

def get_spectrogram(node):
    """STFT power at one cable node: "DAS" spectrogram view.

    ``node`` indexes the cable nodes (0 .. n-1).  Returns flat ``t``
    (segment centres [s]), ``f`` (Hz), ``power`` (shape [n_f, n_t],
    normalised to P/P_max in [0, 1] for display) and the realised
    ``window_s``.
    """
    _require_cable()
    cable = _RUN["cable"]
    node = int(node)
    if not 0 <= node < cable.n:
        raise ValueError(f"node must be in [0, {cable.n - 1}]")
    strain = _RUN["strain"]
    dt = _RUN["dt"]

    duration = strain.shape[0] * dt
    window_s = float(min(SPECTROGRAM_WINDOW_S, 0.5 * duration))
    t, f, sxx = spectrogram(strain[:, node], dt, window_s=window_s,
                            overlap=SPECTROGRAM_OVERLAP)
    power = sxx / sxx.max() if sxx.max() > 0 else sxx
    return {
        "t": _flat(t),
        "f": _flat(f),
        "power": _flat(power),
        "shape": [int(power.shape[0]), int(power.shape[1])],
        "window_s": float(window_s),
    }


def get_fk(u0=None, length=None):
    """Frequency-wavenumber power of the strain record.

    Whole cable by default (the spec's "f-k spectrum across the entire
    cable"); pass ``u0`` [m] and ``length`` [m] to analyse a window of
    the cable instead (``cable_segment``), which sharpens the spectrum
    when depth/crossing angle vary strongly along the line.

    The staircase of an obliquely drawn cable is uniformised first
    (:func:`~tsunami.model.instruments.resample_trace`), because the
    transform assumes uniform samples.

    Returns flat ``f`` (Hz), ``k`` (rad/m), ``power`` (shape [n_f, n_k],
    normalised to P/P_max), the realised window geometry, and the
    window's *direction* metadata for the expected f-k locus
    ``k = slope * f``: ``slope`` [rad/m per Hz] = ``-2 pi cos(theta) / c``
    for the window-mean wave direction angle and depth, ``cos_theta``
    the mean of ``cos(theta)``, and ``mixed_sign`` when the direct wave
    runs opposite ways at the two ends of the window (the window
    straddles the point where the wave crosses the cable perpendicular,
    so the ridges of both directions overlap near ``k = 0``).
    """
    _require_cable()
    cable = _RUN["cable"]
    strain = _RUN["strain"]
    dt = _RUN["dt"]

    if u0 is not None and length is not None:
        seg = cable_segment(cable, float(u0), float(length))
        record = strain[:, seg.index]
        u = seg.u
        u0_out, length_out = float(seg.u[0]), float(seg.u[-1] - seg.u[0])
        nodes = np.asarray(seg.index)
    elif u0 is None and length is None:
        record = strain
        u = cable.u
        u0_out, length_out = 0.0, float(cable.u[-1])
        nodes = None
    else:
        raise ValueError("pass both u0 and length, or neither")

    record, u_uniform = resample_trace(record, u)
    f, k, S = fk_spectrum(record, dt, u_uniform[1] - u_uniform[0])
    power = np.abs(S) ** 2
    if power.max() > 0:
        power = power / power.max()
    # The UI draws f on x and k on y (the notebook's convention), with
    # values row-major in (k, f): return power transposed to [n_k, n_f].
    power_kf = np.ascontiguousarray(power.T)

    # -- expected f-k locus for the analysed window ----------------------
    # The direct wave radiates from the source; its along-cable speed is
    # c / cos(theta), and in fk_spectrum's convention a wave towards
    # increasing u peaks at k < 0 (f > 0), hence slope = -2 pi cos(theta) / c.
    theta = propagation_angle(cable, _RUN["source_xy"])
    cos_t = np.cos(theta if nodes is None else theta[nodes])
    h_win = cable.h if nodes is None else cable.h[nodes]
    c_mean = float(np.sqrt(GRAVITY * float(np.mean(h_win))))
    cos_mean = float(np.mean(cos_t))
    slope = -2.0 * np.pi * cos_mean / c_mean
    mixed_sign = bool(np.any(cos_t > 0) and np.any(cos_t < 0))

    return {
        "f": _flat(f),
        "k": _flat(k),
        "power": _flat(power_kf),
        "shape": [int(power_kf.shape[0]), int(power_kf.shape[1])],
        "u0": u0_out,
        "length": length_out,
        "cos_theta": cos_mean,
        "c_mean": c_mean,
        "slope": slope,
        "mixed_sign": mixed_sign,
    }
