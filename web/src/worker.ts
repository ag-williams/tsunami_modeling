/// <reference lib="webworker" />
// Pyodide Web Worker: owns the Python runtime and the model state.
//
// The UI thread stays responsive because *all* Python runs here.  The
// message protocol is in ./protocol.ts; the Python side is web/py/
// (simbridge.py, which drives the standalone tsunami.model package that
// is copied verbatim from src/tsunami by scripts/copy-python.mjs).

import {
  PYODIDE_CDN,
  type FkMsg,
  type InitMsg,
  type RegionInfoMsg,
  type RunResultMsg,
  type SpectrogramMsg,
  type TtcMsg,
  type WorkerRequest,
  type WorkerResponse,
} from "./protocol";

declare const self: DedicatedWorkerGlobalScope;

// Pyodide has no bundled types; treat it as `any` at this boundary.
let pyodide: any = null;
let bridge: any = null; // PyProxy of the simbridge module

function send(msg: WorkerResponse, transfer: Transferable[] = []): void {
  self.postMessage(msg, transfer);
}

function progress(id: number, phase: string, fraction: number): void {
  send({ type: "progress", id, phase, fraction });
}

/** Recursively create a directory in the Pyodide virtual filesystem. */
function mkdirTree(path: string): void {
  const parts = path.split("/").filter(Boolean);
  let current = "";
  for (const part of parts) {
    current += "/" + part;
    try {
      pyodide.FS.mkdir(current);
    } catch {
      // exists already
    }
  }
}

async function init(req: Extract<WorkerRequest, { type: "init" }>): Promise<InitMsg> {
  progress(req.id, "init", 0.05);
  const mod: any = await import(/* @vite-ignore */ PYODIDE_CDN + "pyodide.mjs");
  pyodide = await mod.loadPyodide({ indexURL: PYODIDE_CDN });

  progress(req.id, "init", 0.35);
  await pyodide.loadPackage(["numpy", "scipy"]);

  // Mount the Python sources (model + bridge) into the virtual FS.
  for (const file of req.pyFiles) {
    const dir = file.path.split("/").slice(0, -1).join("/");
    mkdirTree("/home/pyodide/pylib/" + dir);
    pyodide.FS.writeFile("/home/pyodide/pylib/" + file.path, file.text);
  }
  pyodide.runPython(
    "import sys; sys.path.insert(0, '/home/pyodide/pylib')",
  );
  progress(req.id, "init", 0.8);
  bridge = pyodide.pyimport("simbridge");

  const versions = pyodide.runPython(
    "import sys, numpy, scipy; (sys.version.split()[0], numpy.__version__, scipy.__version__)",
  );
  const [pythonVersion, numpyVersion, scipyVersion] = versions.toJs();
  versions.destroy();
  progress(req.id, "init", 1);
  return {
    pyodideVersion: String(pyodide.version ?? PYODIDE_CDN),
    pythonVersion: String(pythonVersion),
    numpyVersion: String(numpyVersion),
    scipyVersion: String(scipyVersion),
  };
}

function loadRegion(
  req: Extract<WorkerRequest, { type: "loadRegion" }>,
): RegionInfoMsg {
  const info = bridge.load_region(
    req.meta.slug,
    req.elevation,
    req.meta.nx,
    req.meta.ny,
    req.meta.lon[0],
    req.meta.lon[1],
    req.meta.lat[0],
    req.meta.lat[1],
    req.meta.h_min,
  );
  const js = info.toJs();
  info.destroy();
  return {
    slug: String(js.slug),
    waterFraction: Number(js.water_fraction),
    zMin: Number(js.z_min),
    zMax: Number(js.z_max),
  };
}

function run(req: Extract<WorkerRequest, { type: "run" }>): RunResultMsg {
  // A plain JS function, proxied into Python: the model reports its
  // progress through it (see simbridge.run_scenario).
  const onProgress = (fraction: number) => {
    progress(req.id, "run", Number(fraction));
  };
  const result = bridge.run_scenario(
    req.slug,
    req.height,
    req.sourceLonLat[0],
    req.sourceLonLat[1],
    req.cableEnds ?? undefined,
    onProgress,
  );
  const js: any = result.toJs({
    dict_converter: Object.fromEntries,
    create_pyproxies: false,
  });
  result.destroy();
  return {
    times: js.times,
    frames: js.frames,
    shape: js.shape,
    dt: Number(js.dt),
    nSteps: Number(js.n_steps),
    waveMax: Number(js.wave_max),
    cable: js.cable
      ? {
          n: Number(js.cable.n),
          x: js.cable.x,
          y: js.cable.y,
          u: js.cable.u,
          h: js.cable.h,
          lon: js.cable.lon,
          lat: js.cable.lat,
        }
      : null,
    warning: js.warning
      ? {
          tArr: js.warning.t_arr,
          tCoast: js.warning.t_coast,
          tPred: js.warning.t_pred,
          valid: js.warning.valid,
          earliest: Number(js.warning.earliest),
          node: Number(js.warning.node),
          spreadStd: Number(js.warning.spread_std),
          spreadRange: Number(js.warning.spread_range),
          nValid: Number(js.warning.n_valid),
          nNodes: Number(js.warning.n_nodes),
        }
      : null,
    validation: js.validation
      ? {
          tTrueLandfall: Number(js.validation.t_true_landfall),
          errorTarget: js.validation.error_target,
          errorGlobal: js.validation.error_global,
          coastArrival: js.validation.coast_arrival,
          coastValid: js.validation.coast_valid,
          nCoast: Number(js.validation.n_coast),
        }
      : null,
  };
}

function ttc(req: Extract<WorkerRequest, { type: "ttc" }>): TtcMsg {
  const result = bridge.get_time_to_coast(req.slug);
  const js: any = result.toJs({
    dict_converter: Object.fromEntries,
    create_pyproxies: false,
  });
  result.destroy();
  return {
    values: js.values,
    nx: Number(js.nx),
    ny: Number(js.ny),
    tMax: Number(js.t_max),
  };
}

function spectrogram(
  req: Extract<WorkerRequest, { type: "spectrogram" }>,
): SpectrogramMsg {
  const result = bridge.get_spectrogram(req.node);
  const js: any = result.toJs({
    dict_converter: Object.fromEntries,
    create_pyproxies: false,
  });
  result.destroy();
  return {
    t: js.t,
    f: js.f,
    power: js.power,
    shape: js.shape,
    windowS: Number(js.window_s),
  };
}

function fk(req: Extract<WorkerRequest, { type: "fk" }>): FkMsg {
  const u0 = req.window?.u0;
  const length = req.window?.length;
  // undefined converts to Python None (whole-cable analysis).
  const result = bridge.get_fk(u0 ?? undefined, length ?? undefined);
  const js: any = result.toJs({
    dict_converter: Object.fromEntries,
    create_pyproxies: false,
  });
  result.destroy();
  return {
    f: js.f,
    k: js.k,
    power: js.power,
    shape: js.shape,
    u0: Number(js.u0),
    length: Number(js.length),
    cosTheta: Number(js.cos_theta),
    cMean: Number(js.c_mean),
    slope: Number(js.slope),
    mixedSign: Boolean(js.mixed_sign),
  };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    switch (req.type) {
      case "init":
        send({ type: "result", id: req.id, payload: await init(req) });
        break;
      case "loadRegion":
        send({ type: "result", id: req.id, payload: loadRegion(req) });
        break;
      case "run": {
        const payload = run(req);
        // The frame stack is the big one: transfer, don't copy.
        send({ type: "result", id: req.id, payload }, [payload.frames.buffer]);
        break;
      }
      case "ttc": {
        const payload = ttc(req);
        send({ type: "result", id: req.id, payload }, [payload.values.buffer]);
        break;
      }
      case "spectrogram":
        send({ type: "result", id: req.id, payload: spectrogram(req) });
        break;
      case "fk":
        send({ type: "result", id: req.id, payload: fk(req) });
        break;
    }
  } catch (err) {
    send({
      type: "error",
      id: req.id,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
