# tsunami_modeling

Educational tsunami wave simulator — **Phase 3**: a verified linear
long-wave (shallow-water) model (1-D and 2-D, CTCS/leapfrog) now applied to a
**modelled 200 × 200 km coastal region**: smooth variable bathymetry, a simple
reflecting coastline on the right, and absorbing open edges — built to be read,
checked, and later extended to real bathymetry, DAS measurements, and a
browser UI.

## Layout

| Path | Purpose |
|---|---|
| `src/tsunami/model/solver1d.py` | 1-D CTCS (leapfrog) solver for `η_tt = ∂/∂x(g h ∂η/∂x)` |
| `src/tsunami/model/solver2d.py` | 2-D CTCS solver (the doc's 2-D update, Neumann walls incl. corners) + optional `wet` land mask and `damping` sponge |
| `src/tsunami/model/analytics1d.py` | Exact solutions: standing wave, d'Alembert Gaussian, sloping-beach Bessel modes |
| `src/tsunami/model/analytics2d.py` | Exact 2-D rectangular-basin standing wave |
| `src/tsunami/model/bathymetry1d.py` | Analytic bathymetry profiles (constant depth, sloping beach) |
| `src/tsunami/model/bathymetry2d.py` | The modelled region: smooth shelf depth, land mask, coastline |
| `src/tsunami/model/geodata.py` | Rasterio-free geography: `GeoRef`, `land_mask`, `region_from_arrays` (also runs in Pyodide) |
| `src/tsunami/model/bathymetry_raster.py` | Real bathymetry: GeoTIFF -> `Region` (land mask, windowing, smoothing) |
| `src/tsunami/model/instruments.py` | Instrument layer: cable strain equation, f–k spectrum, spectrogram |
| `src/tsunami/model/scenario.py` | Scenario: seismic source, absorbing layer, region run driver |
| `tools/export_regions.py` | Dev-side: GeoTIFFs -> browser-ready float32 arrays + metadata |
| `tests/test_solver1d.py` | pytest: convergence order, wave speed, energy, input validation |
| `tests/test_solver2d.py` | pytest: 2-D convergence, y-uniform reduction vs 1-D, wavefront, energy, CFL |
| `tests/test_bathymetry2d.py` | pytest: region geometry, coastline shape, shoaling, smoothness, validation |
| `tests/test_scenario.py` | pytest: coastline masking vs symmetric reference, energy, sponge, source |
| `tests/test_bathymetry_raster.py` | pytest: raster loading, land mask, window/stride/smoothing, real files |
| `tests/test_instruments.py` | pytest: cable geometry, analysis windows, strain equation, f–k, spectrogram |
| `notebooks/01_validation_1d.ipynb` | Phase 1 validation: three benchmarks vs the analytical solutions |
| `notebooks/02_validation_2d.ipynb` | Phase 2 validation: standing-wave GIF + convergence, circular wavefront |
| `notebooks/03_modeled_region_2d.ipynb` | Phase 3 demo: region map, wave animation, shoaling/reflection/absorption checks |
| `notebooks/04_california_coast.ipynb` | Phase 4 demo: tsunami GIF over real California bathymetry |
| `notebooks/05_cable_strain_fk.ipynb` | Phase 5: cable strain, windowed f–k spectrum, point spectrogram |
| `bathymetry_data/*.tiff` | Real elevation grids (California, Alaska, Cascadia), 1 arc-min GeoTIFF |
| `web/` | **The interactive simulator**: TypeScript UI + Pyodide Web Worker |
| `web/py/simbridge.py` | App-side runner: region/scenario/DAS views for the UI (no modeling) |
| `web/scripts/smoke.mjs` | End-to-end smoke test of the browser stack under real Pyodide (Node) |
| `.github/workflows/deploy.yml` | GitHub Actions: build `web/`, publish to GitHub Pages |
| `final_project_brainstorming.md` | Project scope document |

The wave model (solvers, scenario) is deliberately kept free of UI,
plotting, and file I/O so that it stays legible and verifiable, and so it
can run unchanged in the browser via Pyodide.  The bathymetry loader
(`bathymetry_raster.py`, rasterio) is the one data-ingestion exception:
it is dev-side tooling that turns the repository's GeoTIFFs into arrays,
which is how real data will reach the browser later (pre-exported).

## Getting started

```bash
pixi install          # create the environment (installs `tsunami` editable)
pixi run test         # run the pytest suite
pixi run notebook     # open JupyterLab in notebooks/
```

## The model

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

## Phase 3 — the modelled region (`notebooks/03_modeled_region_2d.ipynb`)

First application of the solver: a synthetic ("modelled") **200 × 200 km** region,
401 × 401 nodes at `dx = dy = 500 m`, built by `bathymetry2d.py`:

* **Bathymetry** — a smooth shelf shoaling from ~4000 m offshore to the linear
  model's **100 m shallow cutoff** at the coast, plus gentle long-wavelength
  undulations (±450 m, tapered to zero at the shore) so the wave speed varies and
  the wavefronts refract: `c = √(gh)` spans **31 → 206 m/s**.
* **Coastline** — a single sinusoidal swell, `x_shore(y) = 150 ± 8 km`, with land
  on the right. Land is excluded by a `wet` mask and every water/land face carries
  zero flux: that *is* `∂η/∂n = 0`, so the wave **reflects off the shore** and land
  stays exactly at η = 0. This is the same mask real bathymetry data will use.
* **Open edges** — a 40 km absorbing layer (Rayleigh-type damping ramped from 0 in
  the interior to 0.15/step at the edge) on the left/bottom/top, so outgoing waves
  leave instead of bouncing back.
* **Source** — impulsive (zero velocity), a **zero-mean** Gaussian wavelet
  (uplift + subsidence ring, peak 2 m), like an earthquake deformation. The zero
  mean matters: the domain average of η is conserved by the operator and the
  sponge damps η_t, so a non-zero-mean source would leave a permanent uniform
  sea-level offset behind.

The solver gained two **optional, default-off** extensions — `wet` (closed
water/land faces) and `damping` (the sponge) — so the Phase 1/2 code path stays
bit-identical (asserted in `tests/test_scenario.py`).

### Results

| check | metric | value |
|---|---|---|
| shoaling, deep ocean (85–115 km, h̄ = 2206 m) | packet speed vs `∫dx/c` | **153.0 vs 146.3 m/s (+4.6%)** |
| shoaling, shelf (115–145 km, h̄ = 1059 m) | packet speed vs `∫dx/c` | **98.3 vs 95.6 m/s (+2.8%)** |
| reflection off the coast | returned peak vs predicted | **957 s vs 924 s (+3.6%)** |
| energy, absorbing edges | `E_end/E_0` | **0.0410** (waves leave the box) |
| energy, reflecting edges (exact invariant) | relative drift | **3.9e-16** |
| absorbing layer vs solid wall | first return at the 50 km probe | **18%** of a wall's reflection |

Supporting verification (in the test suite): a masked half-domain reproduces the
verified full-domain solver with mirror-symmetric initial data to **3.5e-15**
(the method-of-images check of the coastline mask), and the masked, undamped
region conserves the exact leapfrog energy to **1.0e-15**.

The small positive bias in the travel times is physical, not a solver error: as
the packet shoals it *compresses* (its trailing half sits in deeper, faster water
and catches up), so its peak outruns the source-centre travel time — the interval
speeds above already cancel most of it.

## Phase 4 — real bathymetry (`notebooks/04_california_coast.ipynb`)

The model now runs on **real bed elevation** from
`bathymetry_data/california_coast.tiff` (1 arc-minute GeoTIFF, EPSG:4326,
−5495 … +4035 m), loaded by the generic `bathymetry_raster.py` (rasterio).
That loader works unchanged on the other two files (`alaskan_gulf.tiff`,
`cascadia_basin.tiff`) and returns the **same `Region`** the solver already
takes — real and modelled regions are interchangeable.

* **Land mask** — `land_mask(elevation, h_min)`: land is everything not water
  deeper than the 100 m shallow cutoff (`elevation < −h_min`), including
  nodata. Same rule as the modelled region, so the coastline is the same
  reflecting boundary (closed water/land faces, `∂η/∂n = 0`).
* **Grid** — the full 1840 × 1330 km file at `stride=2` (600 × 360 nodes,
  `dx ≈ 3.1 km`, `dy ≈ 3.7 km`; block-averaged downsampling), mild Gaussian
  smoothing (1 cell) to tame grid-scale roughness, projected to metres with a
  local equirectangular map (`dx ≠ dy`, which the solver supports).
* **Run** — zero-mean wavelet source (2 m peak, σ = 30 km) at 128° W, 35.2° N
  in 4839 m of water; absorbing layers on **all four** edges (the coast is
  interior here); 4 h simulated, dt ≈ 9 s, ~1550 steps in ~5 s.
* The notebook itself is deliberately minimal — the GIF is the deliverable.

**What the GIF shows** (colour scale ±0.5 m): the ring leaves the source,
**refracts** toward the coast as it shoals (wave speed drops from ~230 m/s in
the abyssal plain to ~30 m/s at the cutoff), amplifies along the shelf, then
reflects and runs along the shore as **edge waves**, with energy draining out
through the absorbing boundaries.  Wave heights reach ~1.0 m against the coast
from the 2 m source.

The scenario API was generalised for this: `run_modeled_region` is now
`run_region` (Phase 3's name kept as an alias) and `sponge_layer`/`run_region`
take `edges=` so regions with an interior coastline can absorb on all four
sides.

## Phase 5 — fibre-optic cable strain and DAS spectra (`notebooks/05_cable_strain_fk.ipynb`)

The Phase 4 tsunami is collected by a submarine fibre-optic cable and converted
to **longitudinal strain** with the project's instrument equation

```
eps_x = rho g dh / cosh(k h) * [ cos^2(theta) / (2 (lambda + mu))
                                 + 2 (1 - 2 nu) / E ]
```

(`dh` = SSHA `eta`, `h` depth, `k` wavenumber, `theta` the angle between the
wave direction and the cable axis; constants ρ = 1025 kg/m³, λ = 4 GPa,
μ = 2 GPa, ν = 0.23, E = 25 GPa, `k = √2/σ` from the 30 km source wavelet).
All of it lives in the generic `instruments.py`: `straight_cable`,
`cable_segment`, `propagation_angle`, `strain_from_ssh`, `cable_trace`,
`fk_spectrum`, `spectrogram`, `travel_time` — usable on any region and any
cable.

The cable (W→E at y = 570 km, south of the source) is sampled at **every time
step** through a new `on_step` hook on the solver (default off; the plain code
path stays bit-identical), so the record costs ~5 MB instead of a 2.7 GB full
history.

**Analysis window.**  The f–k spectrum is taken over a **38.3 km window** of
the cable (`cable_segment`; start *and* width are free parameters), not the
whole line: across 1530 km the wave speed varies 210 → 90 m/s and the crossing
angle turns through 90°, which smears the spectrum into a wedge.  Inside a
window the depth — and therefore `c` — is nearly constant (**0.1 %** in the
default window at u = 650 km), so the energy collapses to a compact point.
The record is collected once for the whole cable and any window is just a
slice (`seg.index`) — which is exactly how the UI will let a user assess any
38.3 km segment with no re-run.

**Results** (499 nodes × 1553 samples, 9.28 s cadence; default window
u = 651–685 km, 12 nodes):

| output | result |
|---|---|
| cable | 1530 km across the region, depth 103–5086 m, `cos²θ` 0.00–0.95 along it |
| strain record | peak **389 nε** — comfortably DAS-measurable |
| window depth | 4356 m, range 36 m → c constant to **0.1 %** |
| f–k peak ("the dot", **f on x, k on y**) | **f = 2.01 mHz** (T = 8 min), **k = +0.043 rad/km** (λᵤ ≈ 147 km) |
| expected apparent k | `2πf cos θ / c` = 0.028 rad/km — the peak lands within the aperture |
| spectrogram at window centre | time-localised burst at the dominant f, at the predicted 20 min |

The f–k spectrum confirms the model's defining property: **no dispersion** —
the peak sits between the straight ray `k = 2πf/c` and its `cos θ` projection
(the dotted lines on the plot), never on a curved dispersion branch, and the
sign of `k` says which way the dominant train runs through the window (here
`k > 0`: the coast-reflected westward train, stronger than the direct wave).
Why the dot looks like a band at 38.3 km: the apparent wavelength is
`λᵤ = c/(f cos θ)` ≈ 226 km against the window's 34 km node span — **15 % of
a wavelength**, far below the Rayleigh limit — so the band's width is the
*aperture's point-spread* (verified: an ideal plane wave through the same 12
nodes smears identically), while the peak *location* is the measurement
(`k = +0.043 rad/km` vs expected 0.028, inside the aperture).  The notebook
plots the `k`-slice at the dominant frequency for both the 38.3 km and a
150 km window — the same peak at two widths (0.234 vs 0.069 rad/km) — and the
150 km map (`Δk = 0.042 rad/km`, `c` still constant to 0.5 %) resolves the dot
cleanly: wavenumber resolution scales as `2π/width`, the adjustable window's
trade-off.  The strain record also shows the expected anisotropy: it vanishes
where the wave crosses the cable perpendicularly (`cos²θ = 0`) and peaks where
the wave runs along it.

## Roadmap
## Web application (`web/`)

The interactive simulator runs **the same model code in the browser**:
`src/tsunami/` is copied verbatim into the site at build time
(`web/scripts/copy-python.mjs`) and executed by **Pyodide in a Web
Worker** (pinned `v314.0.8` from the jsDelivr CDN; NumPy 2.4 + SciPy
1.18), so the interface stays responsive and no server is involved.

**Layout** — UI and modeling are strictly separate (project requirement):

* `web/src/` — TypeScript UI (no framework): settings panel, canvas map
  (bathymetry / wave-height toggle, click-to-source, straight-cable
  drawing tool), playback bar (play/pause/reverse/fast-forward/scrub),
  and the two DAS panels (cable-point spectrogram, cable-wide f–k).
* `web/src/worker.ts` — the only place Python runs; request/response RPC
  (`web/src/protocol.ts`).
* `web/py/simbridge.py` — app-side orchestration: builds the `Region`
  from the exported arrays, runs one scenario with `on_step` cable
  sampling, and computes `strain_from_ssh` / `spectrogram` /
  `fk_spectrum` on demand.  No modeling lives here.

**Data path** — rasterio/GDAL never runs in the browser:
`tools/export_regions.py` reads the GeoTIFFs dev-side with the exact
notebook pipeline (stride block-averaging + Gaussian smoothing +
`h_min` cutoff), verifies the exported arrays rebuild a bit-identical
`Region` through `geodata.region_from_arrays`, and writes
`web/public/data/<slug>.{bin,json}` (~0.8 MB total for the three
regions).  Re-export with `pixi run python tools/export_regions.py`.

**Simulation** — one click of the map runs 4 h of simulated time on the
region's CFL step (dt ≈ 10 s, ~1500 steps, a few seconds under
Pyodide), saving ~150 wave frames for playback and sampling the cable's
strain record at *every* step for the DAS analyses.  The source is the
Phase 4/5 zero-mean wavelet (σ = 30 km) with absorbing layers on all
four edges -- notebook 04's 150 km damping ramp (the 40 km `DEFAULTS`
sponge is tuned for the 200 km modelled box and reflects far too
strongly on regions this large; `tests/test_boundary_absorption.py`
guards this) -- and the f–k panel shows the whole-cable spectrum
(oblique cables are uniformised by `resample_trace` first).

**Run it locally:**

```bash
pixi run -e web -- npm install    # once (Node comes from pixi)
pixi run web-dev                  # http://localhost:5173
pixi run web-build                # -> web/dist (what Pages serves)
pixi run -e web -- npm run smoke  # end-to-end check under real Pyodide
```

**Deploy** — pushing to `main` runs `.github/workflows/deploy.yml`
(`npm ci && npm run build` -> `actions/deploy-pages`).  One manual step:
repo **Settings → Pages → Source: "GitHub Actions"**.

## Roadmap

* **Done:** the Pyodide web UI (settings panel, bathymetry/wave-height
  map toggle, cable drawing tool, playback controls, cable-point
  spectrogram, f–k spectrum) deployed on GitHub Pages.
* **Later:** f–k window controls (the `cable_segment` path is already in
  `simbridge.get_fk`); DAS refinements (gauge-length averaging, cable
  routing around land, velocity output); more real bathymetry datasets
  load through the same `Region` + `wet` interface (a new GeoTIFF needs
  only one entry in `tools/export_regions.py`).
