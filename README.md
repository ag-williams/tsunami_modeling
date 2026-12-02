# Tsunami Simulator

This repo contains all of the code for an educational tsunami simulator. The Github Pages link for the website may be found here: https://ag-williams.github.io/tsunami_modeling/

## Artificial Intelligence
The OpenCode Go AI harness was extensively used throughout the development of the simulator code. The project idea and direction remains mine and all code and writing completed by the an AI agent was checked over by me.

## Layout

The relevent files as per the GPGN436 final project requirements are:
- `src/tsunami/model/solver2D.py` -> The 2D numerical solver used for the simulation lives here
- `notebooks/02_valididation_2d.ipynb` -> Contains the analytical verification for the numerical solver
- `pixi.toml` and `environment.yml` contain package dependancies
- `bathymetry_data/` -> The geotiff files for the California coast, Cascadia Basin, Gulf of Alaska, Guatemala Basin, and Mariana Trench can be found in this directory. This data was obtained from the [ETOPO Global Relief Model](https://www.ncei.noaa.gov/products/etopo-global-relief-model) in 60 arc second resolution
`web/` -> Code to compile the simulation into the web browser

A more detailed list of files and what they contain may be found at the very bottom of this README file.

## Governing Equation

The following assumptions were made to obtain a 2D hyperbolic equation to model tsunami propagation:
- Long wave: wavelength is much greater than ocean depth. This means no dispersion occurs and the velocity is depth-uniform.
- Small amplitude: the wave height is a lot less than the ocean depth allowing the wave to be linear
- No coreolis force as the model domain remains regional

A simple 2D hyperbolic equation was used to model tsunami propagation:

$$
\eta_{tt} = \frac{\partial}{\partial x}\left( g\,h(x)\,\frac{\partial \eta}{\partial x} \right) = c^2 \eta_{xx} + 2\,c\,c_x\,\eta_x, \qquad c = \sqrt{g\,h}
$$

solved with the CTCS scheme from the document (second order in space
and time):

$$
\eta_i^{n+1} = 2\eta_i^n - \eta_i^{n-1} + \frac{g\,\Delta t^2}{\Delta x^2}\Big[ h_{i+1/2}\left(\eta_{i+1}^n - \eta_i^n\right) - h_{i-1/2}\left(\eta_i^n - \eta_{i-1}^n\right) \Big]
$$

* **Boundaries:** 
    * The coastline boundaries were modeled as no-flow Neumann: `∂η/∂n = 0` This causes the boundary to be a reflective wall.
    * The simulation boundaries for the open ocean were modeled as 150 km sponge.
* **Stability:** `Δt ≤ Δx/c_max` in 1-D; we run at
  `Δt = 0.9 Δx/c_max`. (The document's `Δx/(c_max√2)` is the 2-D limit.)
* **Startup:** `η¹ = η⁰ + Δt·v⁰ + ½Δt²·L(η⁰)`, with `v⁰ = 0` for the
  impulsive sources used here.
 
## Getting started
The `pixi.toml` and `environment.yml` files contain all dependencies used for this repository and simulation.

For pixi environment usage, follow:

```bash
pixi install          # create the environment (installs `tsunami` editable)
pixi run test         # run the pytest suite
pixi run notebook     # open JupyterLab in notebooks/
```

For conda usage:
```bash
conda env create -f environment.yml
conda activate tsunami_modeling
```

## References
To convert tsunami sea surface height anomaly (SSHA) to pressure at the sea floor to distributed accoustic sensing (DAS) measurements, I followed the derivation from [Towards Tsunami Early-Warning with Distributed Acoustic Sensing: Expected Seafloor Strains Induced by Tsunamis (Becerril et all, 2026)](https://link-springer-com.mines.idm.oclc.org/article/10.1007/s00024-026-03940-1). This yeilded an expression to convert the SSHA to strain measured by the fiber optic cable:

$$
\varepsilon_x = \frac{\rho g \Delta h}{\cosh(kh)} \left[ \frac{\cos^2\theta}{2(\lambda + \mu)} + \frac{2(1 - 2\nu)}{E} \right]
$$

where:

- $\varepsilon_x$: total longitudinal strain
- $\rho$: density of sea water
- $g$: gravitational acceleration
- $\Delta h$: sea surface height anomaly (SSHA)
- $k$: wavenumber
- $h$: water depth
- $\theta$: angle between the tsunami wave propagation direction (wavenumber vector) and the cable axis
- $\lambda, \mu$: Lamé's elastic moduli of the seafloor medium
- $\nu$: effective Poisson's ratio of the submarine cable assembly
- $E$: effective Young's modulus of the submarine cable assembly

## File List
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
| `src/tsunami/model/forecast.py` | Coastal warning: eikonal time-to-coast (fast marching), arrival picking, landfall prediction |
| `src/tsunami/model/scenario.py` | Scenario: seismic source, absorbing layer, region run driver |
| `tools/export_regions.py` | Dev-side: GeoTIFFs -> browser-ready float32 arrays + metadata |
| `tools/export_luts.py` | Dev-side: cmocean colormaps -> the heatmaps' LUT tables (`web/src/cmocean_luts.ts`) |
| `tests/test_solver1d.py` | pytest: convergence order, wave speed, energy, input validation |
| `tests/test_solver2d.py` | pytest: 2-D convergence, y-uniform reduction vs 1-D, wavefront, energy, CFL |
| `tests/test_bathymetry2d.py` | pytest: region geometry, coastline shape, shoaling, smoothness, validation |
| `tests/test_scenario.py` | pytest: coastline masking vs symmetric reference, energy, sponge, source |
| `tests/test_bathymetry_raster.py` | pytest: raster loading, land mask, window/stride/smoothing, real files |
| `tests/test_instruments.py` | pytest: cable geometry, analysis windows, strain equation, f–k, spectrogram |
| `tests/test_forecast.py` | pytest: eikonal solver (analytic + scikit-fmm cross-check), arrival picks, prediction |
| `notebooks/01_validation_1d.ipynb` | Phase 1 validation: three benchmarks vs the analytical solutions |
| `notebooks/02_validation_2d.ipynb` | Phase 2 validation: standing-wave GIF + convergence, circular wavefront |
| `notebooks/03_modeled_region_2d.ipynb` | Phase 3 demo: region map, wave animation, shoaling/reflection/absorption checks |
| `notebooks/04_california_coast.ipynb` | Phase 4 demo: tsunami GIF over real California bathymetry |
| `notebooks/05_cable_strain_fk.ipynb` | Phase 5: cable strain, windowed f–k spectrum, point spectrogram |
| `bathymetry_data/*.tiff` | Real elevation grids (California, Cascadia, Gulf of Alaska, Guatemala Basin, Mariana Trench), 1 arc-min ETOPO GeoTIFF |
| `web/` | **The interactive simulator**: TypeScript UI + Pyodide Web Worker |
| `web/py/simbridge.py` | App-side runner: region/scenario/DAS views + landfall prediction for the UI (no modeling) |
| `web/scripts/smoke.mjs` | End-to-end smoke test of the browser stack under real Pyodide (Node) |
| `.github/workflows/deploy.yml` | GitHub Actions: build `web/`, publish to GitHub Pages |
| `final_project_brainstorming.md` | Project scope document |
