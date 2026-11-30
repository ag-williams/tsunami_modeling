"""Boundary-absorption regression test for the web scenario set-up.

Why this exists: the browser bridge once ran with ``scenario.DEFAULTS``'
40 km sponge -- tuned for the 200 km Phase 3 modelled box -- and on the
real 650-1500 km regions the waves bounced off the open domain edges
almost as if the boundary were a solid wall (late-time return measured
at 66% of peak).  The damping ramp has to span a good part of a
wavelength (~130 km for the 30 km wavelet); notebook 04 used 150 km and
returns only ~1.5%.

So this test runs the *actual* browser configuration
(``simbridge.scenario_kwargs()``) on a coarse flat region shaped like
the exported grids (dx ~ 3 km, 630 km across) and asserts the
boundary return is a trace of the peak and far below the
reflective-wall baseline.  It guards the physics and the bridge
configuration at once: if someone narrows the sponge again, this fails.

Run with ``pixi run test``.
"""

import importlib.util
from pathlib import Path

import numpy as np

from tsunami.model.bathymetry2d import Region
from tsunami.model.scenario import run_region

# The app's scenario set-up (web/py/simbridge.py) -- pure Python, so it
# imports under plain CPython here exactly as under Pyodide in the web
# worker.
BRIDGE = Path(__file__).resolve().parent.parent / "web" / "py" / "simbridge.py"
_spec = importlib.util.spec_from_file_location("simbridge", BRIDGE)
simbridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(simbridge)

T_END = 6000.0   # long enough for the wave to reach the edge and return


def _flat_region(nx=211, lx=630e3, depth=4000.0):
    """A fully wet flat box at the exported grids' coarseness (dx ~ 3 km)."""
    x = np.linspace(0.0, lx, nx)
    y = x.copy()
    h = np.full((nx, nx), depth)
    wet = np.ones((nx, nx), dtype=bool)
    elevation = np.full((nx, nx), -depth)
    return Region(x=x, y=y, h=h, wet=wet, elevation=elevation, h_min=100.0)


def _late_ratio(region, **overrides):
    """Late-time max |eta| as a fraction of the run's peak |eta|."""
    kwargs = dict(simbridge.scenario_kwargs())
    kwargs.update(t_end=T_END)
    kwargs.update(overrides)
    cx = 0.5 * (region.x[0] + region.x[-1])
    cy = 0.5 * (region.y[0] + region.y[-1])
    run = run_region(region, amplitude=2.0, source_x=cx, source_y=cy,
                     save_every=20, **kwargs)
    peak = float(np.abs(run.eta).max())
    late = np.abs(run.eta[run.times >= 0.7 * run.times[-1]])
    return float(late.max()) / peak


def test_web_sponge_absorbs_the_boundary_return():
    region = _flat_region()
    absorbed = _late_ratio(region)
    reflective = _late_ratio(region, absorb=False)

    # Measured on this geometry: 0.2% with the 150 km sponge, 4.5% with
    # the too-narrow 40 km one, 36% with no sponge at all.  The bounds
    # sit between the good and the broken case so this test cannot pass
    # with a narrowed sponge again.
    assert absorbed < 0.02
    assert absorbed < 0.10 * reflective


def test_web_scenario_is_notebook_sponge_not_phase3_default():
    """The web sponge is notebook 04's 150 km, not DEFAULTS' 40 km."""
    kwargs = simbridge.scenario_kwargs()
    assert kwargs["sponge_width"] == 150e3
    assert kwargs["sponge_strength"] == 0.15
    assert kwargs["absorb"] is True
    assert set(kwargs["edges"]) == {"left", "right", "bottom", "top"}
