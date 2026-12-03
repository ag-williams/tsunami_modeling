// End-to-end smoke test of the simulation stack under *real* Pyodide in
// Node: load the model + bridge exactly as the browser worker does, load
// one exported region, run a short scenario with a cable, and pull the
// two DAS views.  Catches integration breakage without a browser.
//
//   pixi run -e web -- npm run smoke
//
import { readFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { loadPyodide } from "pyodide";

const webRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const pyRoot = join(webRoot, "public", "py");
const dataRoot = join(webRoot, "public", "data");

function assert(cond, message) {
  if (!cond) {
    console.error(`SMOKE FAIL: ${message}`);
    process.exit(1);
  }
  console.log(`  ok: ${message}`);
}

console.log("loading Pyodide…");
const pyodide = await loadPyodide();
await pyodide.loadPackage(["numpy", "scipy"]);

// Mount the Python sources the way worker.ts does.
const manifest = JSON.parse(readFileSync(join(pyRoot, "manifest.json"), "utf8"));
function mkdirTree(path) {
  let current = "";
  for (const part of path.split("/").filter(Boolean)) {
    current += "/" + part;
    try {
      pyodide.FS.mkdir(current);
    } catch {
      /* exists */
    }
  }
}
for (const rel of manifest.files) {
  const parts = rel.split("/");
  mkdirTree("/home/pyodide/pylib/" + parts.slice(0, -1).join("/"));
  pyodide.FS.writeFile(
    "/home/pyodide/pylib/" + rel,
    readFileSync(join(pyRoot, rel), "utf8"),
  );
}
pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide/pylib')");
const bridge = pyodide.pyimport("simbridge");
assert(true, "simbridge imports under Pyodide");

// ---- load a region -------------------------------------------------------
const slug = "cascadia-basin";
const meta = JSON.parse(readFileSync(join(dataRoot, `${slug}.json`), "utf8"));
const bin = readFileSync(join(dataRoot, `${slug}.bin`));
const elevation = new Float32Array(
  bin.buffer,
  bin.byteOffset,
  bin.byteLength / 4,
);
const infoProxy = bridge.load_region(
  meta.slug,
  elevation,
  meta.nx,
  meta.ny,
  meta.lon[0],
  meta.lon[1],
  meta.lat[0],
  meta.lat[1],
  meta.h_min,
);
const info = infoProxy.toJs();
infoProxy.destroy();
assert(info.water_fraction > 0.5, `region loads (${info.water_fraction} water)`);

// ---- depth-derived time-to-coast map (the "Time to coast" layer) ---------
const ttcProxy = bridge.get_time_to_coast(slug);
const ttc = ttcProxy.toJs({
  dict_converter: Object.fromEntries,
  create_pyproxies: false,
});
ttcProxy.destroy();
assert(
  ttc.values.length === meta.nx * meta.ny && ttc.t_max > 0,
  `time-to-coast map sized, max ${(ttc.t_max / 60).toFixed(1)} min`,
);
assert(
  ttc.nx === meta.nx && ttc.ny === meta.ny,
  "time-to-coast grid shape matches the region",
);

// ---- pick a water source and a water cable from the mask -----------------
const wet = new Uint8Array(meta.nx * meta.ny);
for (let i = 0; i < wet.length; i++) wet[i] = elevation[i] < -meta.h_min ? 1 : 0;

// Source: wet cell nearest the centre.
let best = -1;
let bestD = Infinity;
for (let r = 0; r < meta.ny; r++) {
  for (let c = 0; c < meta.nx; c++) {
    if (!wet[r * meta.nx + c]) continue;
    const d = (c - meta.nx / 2) ** 2 + (r - meta.ny / 2) ** 2;
    if (d < bestD) {
      bestD = d;
      best = r * meta.nx + c;
    }
  }
}
const toLon = (c) => meta.lon[0] + (c / (meta.nx - 1)) * (meta.lon[1] - meta.lon[0]);
const toLat = (r) => meta.lat[0] + (r / (meta.ny - 1)) * (meta.lat[1] - meta.lat[0]);
const srcR = Math.floor(best / meta.nx);
const srcC = best % meta.nx;
assert(best >= 0, "found a wet source cell");

// Cable: the wet row with the longest continuous span, across its middle.
let cableRow = -1;
let cableBest = 0;
for (let r = 0; r < meta.ny; r++) {
  let runLen = 0;
  for (let c = 0; c < meta.nx; c++) {
    runLen = wet[r * meta.nx + c] ? runLen + 1 : 0;
    if (runLen > cableBest) {
      cableBest = runLen;
      cableRow = r;
    }
  }
}
assert(cableBest > 20, `found a ${cableBest}-cell wet span for the cable`);
let runLen = 0;
let runStart = 0;
let spanStart = 0;
for (let c = 0; c < meta.nx; c++) {
  if (wet[cableRow * meta.nx + c]) {
    if (runLen === 0) runStart = c;
    runLen++;
    if (runLen === cableBest) spanStart = runStart;
  } else {
    runLen = 0;
  }
}
const c0 = spanStart + Math.floor(cableBest * 0.15);
const c1 = spanStart + Math.floor(cableBest * 0.85);
const cableEnds = [
  [toLon(c0), toLat(cableRow)],
  [toLon(c1), toLat(cableRow)],
];

// ---- run a short scenario ------------------------------------------------
pyodide.runPython("import simbridge; simbridge.T_END = 900.0");
let progressCalls = 0;
const onProgress = () => {
  progressCalls++;
};
const resultProxy = bridge.run_scenario(
  slug,
  2.0,
  toLon(srcC),
  toLat(srcR),
  cableEnds,
  onProgress,
);
const result = resultProxy.toJs({
  dict_converter: Object.fromEntries,
  create_pyproxies: false,
});
resultProxy.destroy();

const [nSaved, ny, nx] = result.shape;
assert(nSaved >= 2, `frames saved (${nSaved})`);
assert(
  result.frames.length === nSaved * ny * nx,
  `frame buffer size (${result.frames.length})`,
);
assert(result.wave_max > 0, `wave energy present (max ${result.wave_max} m)`);
assert(result.dt > 0 && result.n_steps > 1, `time stepping (dt ${result.dt} s)`);
assert(progressCalls > 0, `progress callback fired (${progressCalls}x)`);

const cable = result.cable;
assert(cable && cable.n > 10, `cable recorded (${cable?.n} nodes)`);
const sshPeak = Math.max(
  ...Array.from({ length: cable.n }, (_, i) => Math.abs(Number(cable.h[i]))),
);
assert(sshPeak > 0, `cable depths present (${sshPeak} m max)`);

// ---- DAS views -----------------------------------------------------------
const node = Math.floor(cable.n / 2);
const specProxy = bridge.get_spectrogram(node);
const spec = specProxy.toJs({
  dict_converter: Object.fromEntries,
  create_pyproxies: false,
});
specProxy.destroy();
assert(spec.shape[0] > 2 && spec.shape[1] > 2, `spectrogram grid ${spec.shape}`);
assert(
  spec.power.length === spec.shape[0] * spec.shape[1],
  "spectrogram buffer size",
);

const fkProxy = bridge.get_fk(undefined, undefined);
const fk = fkProxy.toJs({
  dict_converter: Object.fromEntries,
  create_pyproxies: false,
});
fkProxy.destroy();
assert(fk.shape[0] === fk.k.length && fk.shape[1] === fk.f.length,
  `f-k grid [${fk.shape}] = [nK, nF]`);
assert(fk.power.length === fk.shape[0] * fk.shape[1], "f-k buffer size");
assert(
  Math.abs(Math.max(...fk.power) - 1) < 1e-9,
  "f-k power is normalised to 1",
);
assert(typeof fk.mixed_sign === "boolean", "f-k mixed_sign flag");
assert(
  Number.isFinite(fk.slope) && Number.isFinite(fk.cos_theta) && fk.c_mean > 0,
  `f-k direction metadata (slope ${fk.slope}, cos ${fk.cos_theta})`,
);

// Windowed analysis: same machinery via cable_segment + direction info.
const uMax = Number(cable.u[cable.n - 1]);
const winProxy = bridge.get_fk(uMax * 0.1, uMax * 0.5);
const win = winProxy.toJs({
  dict_converter: Object.fromEntries,
  create_pyproxies: false,
});
winProxy.destroy();
assert(win.u0 > 0 && win.length > 0, `f-k window geometry (${win.u0} + ${win.length})`);
assert(Number.isFinite(win.slope), "f-k windowed direction metadata");

// ---- landfall prediction (cable record + depth only) + validation -----
const warning = result.warning;
const validation = result.validation;
assert(warning && validation, "warning + validation blocks present");
assert(
  warning.t_arr.length === cable.n &&
    warning.t_coast.length === cable.n &&
    warning.t_pred.length === cable.n &&
    warning.n_nodes === cable.n,
  "warning arrays match the cable nodes",
);
assert(validation.n_coast > 0, `coast cells present (${validation.n_coast})`);
assert(
  validation.coast_arrival.length === validation.n_coast &&
    validation.coast_valid.length === validation.n_coast,
  "coast truth arrays sized",
);
assert(
  validation.error_target.length === cable.n &&
    validation.error_global.length === cable.n,
  "error arrays match the cable nodes",
);
if (warning.n_valid > 0) {
  const preds = Array.from(warning.t_pred).filter(Number.isFinite);
  assert(
    Math.abs(Math.min(...preds) - warning.earliest) < 1e-9,
    "earliest = min over node predictions",
  );
  const i = warning.node;
  assert(
    Math.abs(warning.t_arr[i] + warning.t_coast[i] - warning.earliest) < 1e-9,
    "t_pred = t_arr + t_coast at the earliest node",
  );
  assert(
    warning.earliest >= 0 &&
      (Number.isNaN(validation.t_true_landfall) ||
        validation.t_true_landfall >= 0),
    `prediction ${warning.earliest.toFixed(0)} s vs truth ` +
      `${validation.t_true_landfall.toFixed(0)} s`,
  );
} else {
  assert(Number.isNaN(warning.earliest) && warning.node === -1,
    "no usable picks -> no forecast");
}

console.log("SMOKE OK");
