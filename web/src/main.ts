// Application orchestration: settings panel, map, playback and the two
// DAS views.  All physics runs in the Pyodide worker (see worker.ts /
// web/py/simbridge.py); this module only wires DOM events and draws.

import "./styles.css";

import { SPEED_LUT, TEMPO_LUT } from "./cmocean_luts";
import { HeatmapPlot, LinePlot, type HeatmapData } from "./plots";
import { MapView, type MapLayer } from "./map";
import type { CableGeom, RegionMeta, RunResultMsg } from "./protocol";
import { SimClient } from "./simclient";

// Frames per second of playback at 1x (the 5 h run then takes ~24 s).
const BASE_FPS = 8;

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing element #${id}`);
  return el as T;
};

const statusEl = $("status");
const progressEl = $("run-progress");
const runButton = $<HTMLButtonElement>("run-button");
const scrub = $<HTMLInputElement>("scrub");
const timeLabel = $("time-label");
const nodeSlider = $<HTMLInputElement>("node-slider");
const pickLabel = $("pick-label");
const fkInfo = $("fk-info");
const hoverEl = $("map-hover");
const sourceLabel = $("source-label");
const cableInfo = $("cable-info");
const regionDesc = $("region-desc");
const heightSlider = $<HTMLInputElement>("height-slider");
const heightLabel = $("height-label");
const mapWrap = $("map-wrap");
const fkStart = $<HTMLInputElement>("fk-start");
const fkLength = $<HTMLInputElement>("fk-length");
const fkStartLabel = $("fk-start-label");
const fkLengthLabel = $("fk-length-label");
const fkWhole = $<HTMLButtonElement>("fk-whole");
const warningInfo = $("warning-info");
const warnLandfall = $("warn-landfall");
const warnRemaining = $("warn-remaining");
const warnSpread = $("warn-spread");
const warnNode = $("warn-node");
const warnTrue = $("warn-true");
const warnError = $("warn-error");
const errorInfo = $("error-info");
const waveScale = $<HTMLInputElement>("wave-scale");
const waveScaleLabel = $("wave-scale-label");
const zMinInput = $<HTMLInputElement>("z-min");
const zMaxInput = $<HTMLInputElement>("z-max");
const ttcMax = $<HTMLInputElement>("ttc-max");
const ttcMaxLabel = $("ttc-max-label");

function setStatus(text: string, cls = ""): void {
  statusEl.textContent = text;
  statusEl.className = `status ${cls}`;
}

function setProgress(fraction: number): void {
  progressEl.style.width = `${Math.round(fraction * 100)}%`;
}

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

const client = new SimClient();

let meta: RegionMeta | null = null;
let elevation: Float32Array | null = null;
let wet: Uint8Array | null = null;
let run: RunResultMsg | null = null;
let cableGeom: CableGeom | null = null;
let pickNode: number | null = null;

// Geo state mirrored from the map interactions (what a re-run uses).
let sourceState: [number, number] | null = null;
let cableEndsState: [[number, number], [number, number]] | null = null;

// Playback state.
let frame = 0;
let playing = false;
let direction: 1 | -1 = 1;
let speed = 1;
let lastTs: number | null = null;
let frameAccum = 0;

const spectrogramCache = new Map<number, HeatmapData>();

// The depth-derived time-to-coast field of the current region [min],
// fetched on demand for the map layer (bathymetry-only: no run needed).
let ttcCache: { values: Float64Array; tMaxMin: number } | null = null;

// Bumped whenever the DAS/warning views are cleared: an in-flight
// spectrogram / f-k answer from the *previous* state is then dropped.
let plotEpoch = 0;

// ---------------------------------------------------------------------------
// Map + plots
// ---------------------------------------------------------------------------

const map = new MapView($<HTMLCanvasElement>("map-canvas"), {
  onSource: (lonLat) => {
    // Place the source only; the run starts when the user presses
    // "Run simulation" (spec: nothing auto-starts).
    setSource(lonLat);
    setStatus("Source placed — press “Run simulation” to start.");
  },
  onCable: (ends) => {
    cableEndsState = ends;
    cableGeom = null;
    map.setCableGeom(null);
    map.setCableEnds(ends);
    cableInfo.textContent =
      `cable: drawn (${fmtLon(ends[0][0])}, ${fmtLat(ends[0][1])}) → ` +
      `(${fmtLon(ends[1][0])}, ${fmtLat(ends[1][1])}) — re-run to record it`;
    clearDasiPlots();
  },
  onPick: (node) => {
    selectNode(node);
  },
  onHover: (text) => {
    hoverEl.textContent = text;
  },
});

const spectrogramPlot = new HeatmapPlot(
  $<HTMLCanvasElement>("spectrogram-canvas"),
  SPEED_LUT, // cmocean cm.speed
);
spectrogramPlot.setPlaceholder(
  "Draw a cable, run the simulation, then click a point on the cable",
);
const fkPlot = new HeatmapPlot(
  $<HTMLCanvasElement>("fk-canvas"),
  TEMPO_LUT, // cmocean cm.tempo
);
fkPlot.setPlaceholder(
  "Draw a cable and run the simulation to see its f–k spectrum",
);
const errorPlot = new LinePlot($<HTMLCanvasElement>("error-canvas"));
errorPlot.setPlaceholder(
  "Draw a cable and run the simulation to see the per-node prediction error",
);

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

/** One entry of web/public/data/manifest.json (the region dropdown). */
type RegionManifest = { slug: string; name: string; description: string }[];

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return (await res.json()) as T;
}

async function boot(): Promise<void> {
  try {
    setStatus("Loading Python sources…");
    const manifest = await fetchJson<{ files: string[] }>("./py/manifest.json");
    const pyFiles = await Promise.all(
      manifest.files.map(async (path) => ({
        path,
        text: await (await fetch(`./py/${path}`)).text(),
      })),
    );

    setStatus("Starting Pyodide (downloads ~15 MB once)…", "busy");
    const info = await client.init(pyFiles, (_phase, fraction) => {
      setProgress(fraction);
      setStatus(
        `Loading Python runtime & scientific packages… ${Math.round(fraction * 100)}%`,
        "busy",
      );
    });
    setProgress(0);
    setStatus(
      `Ready — Python ${info.pythonVersion}, NumPy ${info.numpyVersion}, SciPy ${info.scipyVersion}`,
    );

    // The region list comes from the export manifest (written by
    // tools/export_regions.py): adding a dataset needs no edits here.
    const regions = await fetchJson<RegionManifest>(
      "./data/manifest.json",
    );
    const select = $<HTMLSelectElement>("region-select");
    select.innerHTML = "";
    for (const item of regions) {
      const option = document.createElement("option");
      option.value = item.slug;
      option.textContent = item.name;
      select.appendChild(option);
    }
    if (regions.length === 0) {
      throw new Error(
        "no regions in data/manifest.json — run tools/export_regions.py",
      );
    }
    await loadRegion(regions[0].slug);
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err instanceof Error ? err.message : err}`, "error");
  }
}

async function loadRegion(slug: string): Promise<void> {
  setStatus(`Loading region ${slug}…`, "busy");
  meta = await fetchJson<RegionMeta>(`./data/${slug}.json`);
  const buf = await (await fetch(`./data/${slug}.bin`)).arrayBuffer();
  elevation = new Float32Array(buf);

  // The land rule, mirrored from tsunami.model.geodata.land_mask:
  // water is strictly deeper than the shallow cutoff.
  wet = new Uint8Array(meta.nx * meta.ny);
  for (let i = 0; i < wet.length; i++) {
    wet[i] = elevation[i] < -meta.h_min ? 1 : 0;
  }

  run = null;
  cableGeom = null;
  pickNode = null;
  sourceState = null;
  cableEndsState = null;
  spectrogramCache.clear();
  ttcCache = null;
  mapWrap.classList.remove("has-run");
  map.setRegion(meta, elevation, wet);
  map.setLayer("bathymetry");
  ($("layer-bathymetry") as HTMLInputElement).checked = true;
  showScaleControls("bathymetry");
  zMinInput.value = String(Math.round(meta.z_min));
  zMaxInput.value = String(Math.round(meta.z_max));
  regionDesc.textContent =
    `${meta.description} — ${meta.nx}×${meta.ny} nodes, ` +
    `${fmtKm(meta.dx_m)}×${fmtKm(meta.dy_m)} per cell`;
  cableInfo.textContent = "cable: none drawn";
  clearDasiPlots();
  resetPlayback();

  // Sensible default source: the water cell nearest the map centre.
  setSource(defaultSource());
  await client.loadRegion(meta, elevation);
  setStatus(`Ready — ${meta.name}. Press “Run simulation” to start.`);
}

function defaultSource(): [number, number] {
  const m = meta!;
  let best = 0;
  let bestD = Infinity;
  const cx = (m.nx - 1) / 2;
  const cy = (m.ny - 1) / 2;
  for (let r = 0; r < m.ny; r++) {
    for (let c = 0; c < m.nx; c++) {
      if (!wet![r * m.nx + c]) continue;
      const d = (c - cx) ** 2 + (r - cy) ** 2;
      if (d < bestD) {
        bestD = d;
        best = r * m.nx + c;
      }
    }
  }
  const r = Math.floor(best / m.nx);
  const c = best % m.nx;
  return [
    m.lon[0] + (c / (m.nx - 1)) * (m.lon[1] - m.lon[0]),
    m.lat[0] + (r / (m.ny - 1)) * (m.lat[1] - m.lat[0]),
  ];
}

function setSource(lonLat: [number, number]): void {
  sourceState = lonLat;
  map.setSource(lonLat);
  sourceLabel.textContent = `source: ${fmtLon(lonLat[0])}, ${fmtLat(lonLat[1])}`;
}

// ---------------------------------------------------------------------------
// Running the simulation
// ---------------------------------------------------------------------------

async function doRun(): Promise<void> {
  if (!meta) return;
  if (!sourceState) {
    setStatus("Click the map to place the tsunami source first.", "error");
    return;
  }

  runButton.disabled = true;
  playing = false;
  plotEpoch++; // in-flight DAS answers describe the previous run
  setStatus("Running simulation…", "busy");
  setProgress(0);
  try {
    run = await client.run(
      meta.slug,
      parseFloat(heightSlider.value),
      sourceState,
      cableEndsState,
      (_phase, fraction) => setProgress(fraction),
    );
    setProgress(1);
    setTimeout(() => setProgress(0), 400);

    cableGeom = run.cable;

    // Wave colour scale: the slider spans 0 .. initial wave height and
    // defaults to the full height after every run.
    const height = parseFloat(heightSlider.value);
    waveScale.max = String(height);
    waveScale.step = String(Math.max(0.01, height / 200));
    waveScale.value = String(height);
    waveScaleLabel.textContent = `± ${height.toFixed(2)} m`;

    map.setRun(run.frames, run.shape, height);
    map.setWaveScale(height);
    map.setCableEnds(cableEndsState);
    map.setCableGeom(cableGeom);
    map.setLayer("wave");
    mapWrap.classList.add("has-run");
    ($("layer-wave") as HTMLInputElement).checked = true;
    showScaleControls("wave");

    scrub.max = String(run.shape[0] - 1);
    nodeSlider.max = cableGeom ? String(cableGeom.n - 1) : "1";
    spectrogramCache.clear();

    if (cableGeom) {
      const depthMin = Math.min(...cableGeom.h);
      const depthMax = Math.max(...cableGeom.h);
      cableInfo.textContent =
        `cable: ${fmtKm(cableGeom.u[cableGeom.n - 1])}, ${cableGeom.n} nodes, ` +
        `depth ${fmtKm(depthMin)}–${fmtKm(depthMax)}`;
      selectNode(Math.floor(cableGeom.n / 2));
      configureFkControls();
      void refreshFk();
    } else {
      cableInfo.textContent = "cable: none drawn";
      // No cable in this run: wipe every DAS/warning view so nothing
      // from the previous simulation stays on screen.
      pickNode = null;
      nodeSlider.value = "0";
      map.setPickNode(null);
      map.setWarningNode(null);
      clearDasiPlots();
    }
    updateWarning();

    frame = 0;
    frameAccum = 0;
    direction = 1;
    updateDirectionButton();
    playing = true;
    updatePlayButton();
    startLoop();
    setStatus(
      `Simulated ${fmtDuration(run.times[run.shape[0] - 1])} in ${run.nSteps} steps ` +
        `(dt = ${run.dt.toFixed(1)} s) — playback ${run.shape[0]} frames`,
    );
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err instanceof Error ? err.message : err}`, "error");
  } finally {
    runButton.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Playback
// ---------------------------------------------------------------------------

function resetPlayback(): void {
  playing = false;
  frame = 0;
  frameAccum = 0;
  direction = 1;
  scrub.value = "0";
  timeLabel.textContent = "simulated time: —";
  updatePlayButton();
  updateDirectionButton();
}

function startLoop(): void {
  if (lastTs !== null) return; // already running
  lastTs = performance.now();
  const step = (ts: number) => {
    const prev = lastTs ?? ts;
    lastTs = ts;
    if (playing && run) {
      const dtSec = Math.min(0.25, (ts - prev) / 1000);
      frameAccum += direction * speed * BASE_FPS * dtSec;
      const n = run.shape[0];
      while (frameAccum >= 1 || frameAccum <= -1) {
        const sign = Math.sign(frameAccum);
        const next = frame + sign;
        frameAccum -= sign;
        if (next < 0 || next >= n) {
          playing = false;
          updatePlayButton();
          frameAccum = 0;
          break;
        }
        frame = next;
      }
      renderFrame();
    }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function renderFrame(): void {
  if (!run) return;
  map.setFrame(frame);
  scrub.value = String(frame);
  timeLabel.textContent =
    `simulated time: ${fmtDuration(run.times[frame])} — of ` +
    `${fmtDuration(run.times[run.shape[0] - 1])}` +
    ` · frame ${frame + 1}/${run.shape[0]}`;
  updateWarningRemaining();
}

function updatePlayButton(): void {
  $("btn-play").innerHTML = playing ? "&#10074;&#10074;" : "&#9654;";
}

function updateDirectionButton(): void {
  $("btn-reverse").innerHTML = direction === 1 ? "&#8644; Fwd" : "&#8644; Rev";
}

// ---------------------------------------------------------------------------
// DAS views
// ---------------------------------------------------------------------------

function clearDasiPlots(): void {
  plotEpoch++; // drop in-flight answers from the previous state
  pickLabel.textContent = "select a point on the cable";
  fkInfo.textContent = "";
  configureFkControls(false);
  map.setFkWindow(null);
  updateWarning();
  spectrogramPlot.setPlaceholder(
    "Draw a cable, run the simulation, then click a point on the cable",
  );
  fkPlot.setPlaceholder(
    "Draw a cable and run the simulation to see its f–k spectrum",
  );
}

// ---------------------------------------------------------------------------
// Coastal warning: landfall predicted from the cable record + depth only
// ---------------------------------------------------------------------------

/** Fill (or clear) the warning panel and the per-node error plot. */
function updateWarning(): void {
  const w = run?.warning ?? null;
  const v = run?.validation ?? null;
  const empty = !run || !w || !cableGeom;
  if (empty) {
    for (const el of [
      warnLandfall,
      warnRemaining,
      warnSpread,
      warnNode,
      warnTrue,
      warnError,
    ]) {
      el.textContent = "—";
    }
    warningInfo.textContent = "";
    errorInfo.textContent = "";
    map.setWarningNode(null);
    errorPlot.setPlaceholder(
      "Draw a cable and run the simulation to see the per-node prediction error",
    );
    return;
  }
  const c = cableGeom!;
  const finite = (x: number): boolean => Number.isFinite(x);

  warningInfo.textContent =
    `${w!.nValid}/${w!.nNodes} nodes with a usable pick`;
  warnLandfall.textContent = finite(w!.earliest)
    ? `t = ${fmtDuration(w!.earliest)}`
    : "no usable node picks";
  warnSpread.textContent =
    finite(w!.spreadStd) && w!.nValid > 1
      ? `± ${fmtDuration(w!.spreadStd)} (range ${fmtDuration(w!.spreadRange)})`
      : "—";
  warnNode.textContent = w!.node >= 0
    ? `${fmtKm(c.u[w!.node])} along the cable · depth ${fmtKm(c.h[w!.node])}`
    : "—";
  map.setWarningNode(w!.node >= 0 ? w!.node : null);
  warnTrue.textContent = v && finite(v.tTrueLandfall)
    ? `t = ${fmtDuration(v.tTrueLandfall)}`
    : "—";
  warnError.textContent =
    v && finite(v.tTrueLandfall) && finite(w!.earliest)
      ? fmtSignedDuration(w!.earliest - v.tTrueLandfall)
      : "—";
  updateWarningRemaining();

  if (v) {
    const km = Float64Array.from(c.u, (u) => u / 1000);
    const toMin = (s: Float64Array): Float64Array =>
      Float64Array.from(s, (x) => x / 60);
    errorPlot.draw({
      x: km,
      series: [
        {
          y: toMin(v.errorTarget),
          label: "vs arrival at node's nearest shore point",
          color: "#1f77b4",
        },
      ],
      xLabel: "cable position u [km]",
      yLabel: "prediction error [min]",
      xFormat: (x) => x.toFixed(0),
      yFormat: (y) => y.toFixed(1),
      zeroLine: true,
    });
    errorInfo.textContent = `zero = perfect`;
  }
}

/** The "warning time" cell follows the playback head. */
function updateWarningRemaining(): void {
  const w = run?.warning ?? null;
  if (!run || !w || !Number.isFinite(w.earliest)) {
    warnRemaining.textContent = "—";
    return;
  }
  const tNow = run.times[frame];
  const left = w.earliest - tNow;
  warnRemaining.textContent =
    left >= 0
      ? `${fmtDuration(left)} (from t = ${fmtDuration(tNow)})`
      : `landfall passed ${fmtDuration(-left)} ago`;
}

// ---------------------------------------------------------------------------
// f-k analysis window (start + length along the cable)
// ---------------------------------------------------------------------------

function fkTotalKm(): number {
  return cableGeom ? cableGeom.u[cableGeom.n - 1] / 1000 : 0;
}

function updateFkLabels(): void {
  fkLengthLabel.textContent = `${parseFloat(fkLength.value).toFixed(0)} km`;
  fkStartLabel.textContent = `${parseFloat(fkStart.value).toFixed(0)} km`;
}

function configureFkControls(enabled = !!cableGeom): void {
  fkStart.disabled = !enabled;
  fkLength.disabled = !enabled;
  fkWhole.disabled = !enabled;
  if (!enabled) {
    fkStartLabel.textContent = "—";
    fkLengthLabel.textContent = "—";
    return;
  }
  const totalKm = Math.ceil(fkTotalKm());
  fkLength.min = "50"; // keep enough nodes for a meaningful transform
  fkLength.max = String(totalKm);
  fkLength.value = String(totalKm); // default: whole cable
  fkStart.min = "0";
  fkStart.max = "0"; // no room to slide until the length shrinks
  fkStart.value = "0";
  updateFkLabels();
}

/** The requested window (metres), or undefined for the whole cable. */
function fkWindow(): { u0: number; length: number } | undefined {
  if (!cableGeom) return undefined;
  const lengthKm = parseFloat(fkLength.value);
  const startKm = parseFloat(fkStart.value);
  if (lengthKm >= fkTotalKm() - 1e-6) return undefined; // whole cable
  return { u0: startKm * 1000, length: lengthKm * 1000 };
}

function selectNode(node: number): void {
  if (!cableGeom) return;
  pickNode = Math.max(0, Math.min(cableGeom.n - 1, node));
  map.setPickNode(pickNode);
  nodeSlider.value = String(pickNode);
  pickLabel.textContent =
    `u = ${fmtKm(cableGeom.u[pickNode])} · depth ${fmtKm(cableGeom.h[pickNode])}` +
    ` · node ${pickNode + 1}/${cableGeom.n}`;
  void refreshSpectrogram(pickNode);
}

async function refreshSpectrogram(node: number): Promise<void> {
  const epoch = plotEpoch;
  const cached = spectrogramCache.get(node);
  if (cached) {
    spectrogramPlot.draw(cached);
    return;
  }
  try {
    const msg = await client.spectrogram(node);
    if (epoch !== plotEpoch) return; // state was cleared meanwhile
    const data: HeatmapData = {
      x: msg.t,
      y: msg.f,
      values: msg.power,
      xLabel: "sim time [h:min:s]",
      yLabel: "frequency [mHz]",
      xFormat: (v) => fmtClock(v),
      yFormat: (v) => (v * 1000).toFixed(2),
      // The tsunami band only: 0-10 mHz (the STFT spans to Nyquist).
      yRange: [0, 0.01],
    };
    spectrogramCache.set(node, data);
    if (pickNode === node) spectrogramPlot.draw(data);
  } catch (err) {
    console.error(err);
    spectrogramPlot.setPlaceholder(
      `Spectrogram failed: ${err instanceof Error ? err.message : err}`,
    );
  }
}

async function refreshFk(): Promise<void> {
  const epoch = plotEpoch;
  const win = fkWindow();
  // Highlight the analysed stretch on the map (whole cable by default).
  if (cableGeom) {
    map.setFkWindow(win ?? { u0: 0, length: cableGeom.u[cableGeom.n - 1] });
  }
  try {
    const msg = await client.fk(win);
    if (epoch !== plotEpoch) return; // state was cleared meanwhile
    // The tsunami lobe: f = 0..5 mHz (the negative half of a real
    // record is its conjugate mirror) and ±0.5 rad/km.
    const fMax = 0.005;
    // Expected f-k locus k = slope * f through the origin: the direct
    // wave runs at c / cos(theta) along the cable, and fk_spectrum puts
    // a wave toward increasing u at k < 0 for f > 0.
    const slope = msg.slope;
    const direction = msg.mixedSign
      ? "window straddles the wave-crossing point — both travel " +
        "directions, ridge near k = 0"
      : msg.cosTheta > 0
        ? "wave runs toward the u = L end (ridge at k < 0)"
        : "wave runs toward the u = 0 end (ridge at k > 0)";
    fkPlot.draw({
      x: msg.f,
      y: msg.k,
      values: msg.power,
      xLabel: "frequency [mHz]",
      yLabel: "wavenumber k [rad/km]",
      xFormat: (v) => (v * 1000).toFixed(2),
      yFormat: (v) => (v * 1000).toFixed(3),
      xRange: [0, fMax],
      yRange: [-5e-4, 5e-4],
      line: { x: [0, fMax], y: [0, slope * fMax] },
      notes: [
        { text: "+k → toward u = 0", corner: "tl" },
        { text: "−k → toward u = L", corner: "bl" },
      ],
    });
    const where = win
      ? `u = ${fmtKm(msg.u0)}–${fmtKm(msg.u0 + msg.length)}`
      : "whole cable";
    fkInfo.textContent =
      `${where} · ${fmtKm(msg.length)} aperture · ` +
      `Δk = ${((2 * Math.PI / msg.length) * 1000).toFixed(3)} rad/km · ` +
      `${direction} · expected slope ` +
      `${slope >= 0 ? "+" : ""}${slope.toFixed(3)} rad/km per mHz`;
  } catch (err) {
    console.error(err);
    fkPlot.setPlaceholder(
      `f–k failed: ${err instanceof Error ? err.message : err}`,
    );
  }
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

function fmtClock(s: number): string {
  const total = Math.max(0, Math.round(s));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const sec = total % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
}

/** Spelled-out duration for the time bar: "0 h 23 min 15 s". */
function fmtDuration(s: number): string {
  const total = Math.max(0, Math.round(s));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const sec = total % 60;
  return `${h} h ${m} min ${sec} s`;
}

function fmtKm(meters: number): string {
  return `${(meters / 1000).toFixed(meters < 10000 ? 2 : 0)} km`;
}

/** Signed duration, e.g. "+0 h 3 min 20 s" / "−0 h 5 min 0 s". */
function fmtSignedDuration(s: number): string {
  return `${s >= 0 ? "+" : "−"}${fmtDuration(Math.abs(s))}`;
}

function fmtLon(lon: number): string {
  return `${Math.abs(lon).toFixed(2)}°${lon < 0 ? "W" : "E"}`;
}

function fmtLat(lat: number): string {
  return `${Math.abs(lat).toFixed(2)}°${lat < 0 ? "S" : "N"}`;
}

// ---------------------------------------------------------------------------
// Map layer + colour scale
// ---------------------------------------------------------------------------

/** Show only the colour-scale controls of the active map layer. */
function showScaleControls(layer: MapLayer): void {
  for (const [id, key] of [
    ["scale-wave", "wave"],
    ["scale-bathymetry", "bathymetry"],
    ["scale-ttc", "ttc"],
  ] as const) {
    $(id).hidden = key !== layer;
  }
}

async function setMapLayer(layer: MapLayer): Promise<void> {
  if (layer === "ttc") {
    const ttc = await loadTtc();
    if (!ttc) return; // fetch failed: leave the previous layer showing
    map.setTtc(ttc.values, ttc.tMaxMin);
    ttcMax.max = String(ttc.tMaxMin);
    ttcMax.step = String(Math.max(0.05, ttc.tMaxMin / 200));
    ttcMax.value = String(ttc.tMaxMin);
    ttcMaxLabel.textContent = fmtDuration(ttc.tMaxMin * 60);
  }
  map.setLayer(layer);
  showScaleControls(layer);
}

/** The region's depth-derived time-to-coast field [min], fetched at most
 *  once per region (the eikonal solve is pure bathymetry). */
async function loadTtc(): Promise<
  { values: Float64Array; tMaxMin: number } | null
> {
  if (ttcCache) return ttcCache;
  setStatus("Computing the depth-derived time-to-coast map…", "busy");
  try {
    const msg = await client.ttc(meta!.slug);
    ttcCache = {
      values: Float64Array.from(msg.values, (x) => x / 60),
      tMaxMin: msg.tMax / 60,
    };
    setStatus(`Ready — ${meta!.name}.`);
    return ttcCache;
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err instanceof Error ? err.message : err}`, "error");
    return null;
  }
}

// ---------------------------------------------------------------------------
// DOM wiring
// ---------------------------------------------------------------------------

$("region-select").addEventListener("change", (e) => {
  void loadRegion((e.target as HTMLSelectElement).value);
});

heightSlider.addEventListener("input", () => {
  heightLabel.textContent = `${parseFloat(heightSlider.value).toFixed(1)} m`;
});

for (const [id, mode] of [
  ["mode-source", "source"],
  ["mode-cable", "cable"],
] as const) {
  $(id).addEventListener("change", () => map.setMode(mode));
}

for (const [id, layer] of [
  ["layer-bathymetry", "bathymetry"],
  ["layer-wave", "wave"],
  ["layer-ttc", "ttc"],
] as const) {
  $(id).addEventListener("change", () => void setMapLayer(layer));
}

waveScale.addEventListener("input", () => {
  const v = parseFloat(waveScale.value);
  waveScaleLabel.textContent = `± ${v.toFixed(2)} m`;
  map.setWaveScale(v);
});

const applyZRange = (): void => {
  const lo = parseFloat(zMinInput.value);
  const hi = parseFloat(zMaxInput.value);
  map.setZRange(
    Number.isFinite(lo) && Number.isFinite(hi) && hi > lo ? [lo, hi] : null,
  );
};
zMinInput.addEventListener("change", applyZRange);
zMaxInput.addEventListener("change", applyZRange);

ttcMax.addEventListener("input", () => {
  const v = parseFloat(ttcMax.value);
  ttcMaxLabel.textContent = fmtDuration(v * 60);
  map.setTtcScale(v);
});

$("cable-clear").addEventListener("click", () => {
  cableEndsState = null;
  cableGeom = null;
  pickNode = null;
  map.setCableEnds(null);
  map.setCableGeom(null);
  map.setPickNode(null);
  cableInfo.textContent = "cable: none drawn";
  clearDasiPlots();
});

runButton.addEventListener("click", () => void doRun());

$("btn-play").addEventListener("click", () => {
  if (!run) return;
  if (!playing && frame === run.shape[0] - 1 && direction === 1) frame = 0;
  if (!playing && frame === 0 && direction === -1) frame = run.shape[0] - 1;
  playing = !playing;
  updatePlayButton();
  startLoop();
});

$("btn-reverse").addEventListener("click", () => {
  direction = direction === 1 ? -1 : 1;
  updateDirectionButton();
});

$("btn-restart").addEventListener("click", () => {
  frame = 0;
  frameAccum = 0;
  renderFrame();
});

scrub.addEventListener("input", () => {
  playing = false;
  updatePlayButton();
  frame = parseInt(scrub.value, 10);
  frameAccum = 0;
  renderFrame();
});

$("speed-select").addEventListener("change", (e) => {
  speed = parseFloat((e.target as HTMLSelectElement).value);
});

nodeSlider.addEventListener("input", () => {
  selectNode(parseInt(nodeSlider.value, 10));
});

fkLength.addEventListener("input", () => {
  // Shorter windows may slide along the cable; keep start + length inside.
  const totalKm = fkTotalKm();
  const lengthKm = parseFloat(fkLength.value);
  fkStart.max = String(Math.max(0, Math.round(totalKm - lengthKm)));
  if (parseFloat(fkStart.value) > parseFloat(fkStart.max)) {
    fkStart.value = fkStart.max;
  }
  updateFkLabels();
  void refreshFk();
});

fkStart.addEventListener("input", () => {
  updateFkLabels();
  void refreshFk();
});

fkWhole.addEventListener("click", () => {
  configureFkControls();
  void refreshFk();
});

void boot();
