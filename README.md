# tsunami_modeling

Educational tsunami wave simulator — **Phase 1**: a verified 1-D linear
long-wave (shallow-water) model, built to be read, checked, and later
extended to 2-D, DAS measurements, and a browser UI.

## Layout

| Path | Purpose |
|---|---|
| `src/tsunami/model/solver1d.py` | 1-D CTCS (leapfrog) solver for `η_tt = ∂/∂x(g h ∂η/∂x)` |
| `src/tsunami/model/analytics1d.py` | Exact solutions: standing wave, d'Alembert Gaussian, sloping-beach Bessel modes |
| `src/tsunami/model/bathymetry1d.py` | Analytic bathymetry profiles (constant depth, sloping beach) |
| `tests/test_solver1d.py` | pytest suite: convergence order, wave speed, energy, input validation |
| `notebooks/01_validation_1d.ipynb` | Validation notebook: three benchmarks vs the analytical solutions |
| `final_project_brainstorming.md` | Project scope document |

The modeling code is deliberately kept free of UI, plotting, and file
I/O so that it stays legible and verifiable, and so it can later run
unchanged in the browser via Pyodide. UI code will live separately in
later phases.

## Getting started

```bash
pixi install          # create the environment (installs `tsunami` editable)
pixi run test         # run the pytest suite
pixi run notebook     # open JupyterLab in notebooks/
```

## The model (Phase 1)

Under the document's assumptions (long wave, small amplitude, inviscid,
rigid static seabed, flat domain) the linear shallow-water equations
reduce to

```
η_tt = ∂/∂x ( g h(x) ∂η/∂x ) = c² η_xx + 2 c c_x η_x ,   c = √(g h)
```

solved with the CTCS scheme from the document (second order in space
and time):

```
η_i^{n+1} = 2η_i^n − η_i^{n−1} + (g Δt²/Δx²)
            [ h_{i+1/2}(η_{i+1}^n − η_i^n) − h_{i−1/2}(η_i^n − η_{i−1}^n) ]
```

* **Boundaries:** no-flow Neumann `∂η/∂n = 0` (reflective walls) via
  mirrored ghost nodes; `bc="periodic"` for travelling-wave tests.
* **Stability:** `Δt ≤ Δx/c_max` in 1-D; we run at
  `Δt = 0.9 Δx/c_max`. (The document's `Δx/(c_max√2)` is the 2-D limit.)
* **Startup:** `η¹ = η⁰ + Δt·v⁰ + ½Δt²·L(η⁰)`, with `v⁰ = 0` for the
  impulsive sources used here.

## Validation results (notebook `01_validation_1d.ipynb`)

| Benchmark | Metric | Value |
|---|---|---|
| Standing wave, closed basin | min measured convergence order | 2.00 |
| Standing wave, 2 periods | relative energy drift | 1.3e-5 |
| Travelling Gaussian, periodic | amplitude ratio (numeric/exact) | 1.0001 |
| Travelling Gaussian, periodic | peak offset | 0.47 cells |
| Sloping beach `h = αx` (Bessel mode) | max \|error\| after one period | 2.0e-4 m |

## Roadmap

* **Phase 2 (next):** 2-D solver `solver2d.py` + `notebooks/02_validation_2d.ipynb`
  (2-D standing wave in a rectangular basin, y-uniform reduction vs the 1-D
  solver for variable-depth verification, point-source wavefront-speed check).
* **Later:** velocity/strain output for DAS spectrograms and f–k spectra,
  real bathymetry datasets for the three regions, and the Pyodide-based web UI
  (settings panel, map with bathymetry/wave-height toggle, cable drawing tool).
