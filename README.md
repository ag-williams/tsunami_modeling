# tsunami_modeling

Educational tsunami wave simulator — **Phase 1**: a verified 1-D linear
long-wave (shallow-water) model, built to be read, checked, and later
extended to 2-D, DAS measurements, and a browser UI.

## Layout

| Path | Purpose |
|---|---|
| `src/tsunami/model/solver1d.py` | 1-D CTCS (leapfrog) solver for `η_tt = ∂/∂x(g h ∂η/∂x)` |
| `src/tsunami/model/solver2d.py` | 2-D CTCS solver (the doc's 2-D update, Neumann walls incl. corners) |
| `src/tsunami/model/analytics1d.py` | Exact solutions: standing wave, d'Alembert Gaussian, sloping-beach Bessel modes |
| `src/tsunami/model/analytics2d.py` | Exact 2-D rectangular-basin standing wave |
| `src/tsunami/model/bathymetry1d.py` | Analytic bathymetry profiles (constant depth, sloping beach) |
| `tests/test_solver1d.py` | pytest: convergence order, wave speed, energy, input validation |
| `tests/test_solver2d.py` | pytest: 2-D convergence, y-uniform reduction vs 1-D, wavefront, energy, CFL |
| `notebooks/01_validation_1d.ipynb` | Phase 1 validation: three benchmarks vs the analytical solutions |
| `notebooks/02_validation_2d.ipynb` | Phase 2 validation: standing-wave GIF + convergence, circular wavefront |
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

## Validation results

### Phase 1 — `notebooks/01_validation_1d.ipynb`

| Benchmark | Metric | Value |
|---|---|---|
| Standing wave, closed basin | min measured convergence order | 2.00 |
| Standing wave, 2 periods | relative energy drift | ~1e-14 |
| Travelling Gaussian, periodic | amplitude ratio (numeric/exact) | 1.0001 |
| Travelling Gaussian, periodic | peak offset | 0.47 cells |
| Sloping beach `h = αx` (Bessel mode) | max \|error\| after one period | 2.0e-4 m |

### Phase 2 — `notebooks/02_validation_2d.ipynb`

| Benchmark | Metric | Value |
|---|---|---|
| 2-D standing wave, modes (1,1)/(2,1) | min measured convergence order | 2.00 |
| 2-D standing wave, 2 periods | relative energy drift | 9e-16 |
| Circular wavefront | ring speed / c | 1.001 |
| Circular wavefront | mirror-symmetry residual | 0 (bit-exact) |
| y-uniform reduction (in tests only) | max \|η₂D − η₁D\| | < 1e-9 m |

The discrete wave energy is an **exact invariant** of the leapfrog scheme (half-step
velocities + cross-level flux-gradient potential), so the drift column above is pure
round-off — a sharp regression signal if anything in the solver changes.

## Roadmap

* **Later phases:** velocity/strain output for DAS spectrograms and f–k spectra,
  real bathymetry datasets for the three regions, and the Pyodide-based web UI
  (settings panel, map with bathymetry/wave-height toggle, cable drawing tool).
