// Shared message protocol between the main thread and the Pyodide worker.
//
// Every request carries an `id`; the worker answers exactly one
// `result` or `error` with the same `id`, and may send any number of
// `progress` messages in between.  Arrays cross the boundary as typed
// arrays (structured clone; the big frame stack is transferred).

/** Pyodide runtime + package CDN, pinned (matches web/package.json). */
export const PYODIDE_CDN = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

/** Dataset metadata as exported by tools/export_regions.py. */
export interface RegionMeta {
  slug: string;
  name: string;
  description: string;
  source_file: string;
  nx: number;
  ny: number;
  h_min: number;
  /** Pixel-centre lon/lat of the first (sw) and last (ne) node. */
  lon: [number, number];
  lat: [number, number];
  z_min: number;
  z_max: number;
  dx_m: number;
  dy_m: number;
}

/** Geometry of one straight fibre-optic cable after a run. */
export interface CableGeom {
  n: number;
  x: Float64Array;
  y: Float64Array;
  u: Float64Array;
  h: Float64Array;
  lon: Float64Array;
  lat: Float64Array;
}

export interface RunResultMsg {
  times: Float64Array; // (n_saved,) simulated times [s]
  frames: Float32Array; // (n_saved * ny * nx,) wave height [m], C order
  shape: [number, number, number]; // [n_saved, ny, nx]
  dt: number;
  nSteps: number;
  waveMax: number;
  cable: CableGeom | null;
}

export interface SpectrogramMsg {
  t: Float64Array; // segment centre times [s]
  f: Float64Array; // frequencies [Hz]
  power: Float64Array; // (nF * nT,) normalised P/P_max
  shape: [number, number]; // [nF, nT]
  windowS: number;
}

export interface FkMsg {
  f: Float64Array; // frequencies [Hz]
  k: Float64Array; // wavenumbers [rad/m]
  power: Float64Array; // (nK * nF,) normalised P/P_max, row-major (k, f)
  shape: [number, number]; // [nK, nF] = rows (k) x cols (f)
  u0: number;
  length: number;
  /** Window-mean cos(theta): sign = travel direction along the cable. */
  cosTheta: number;
  /** Mean shallow-water speed in the window [m/s]. */
  cMean: number;
  /** Expected f-k locus k = slope * f [rad/m per Hz] (signed). */
  slope: number;
  /** Window straddles the wave-crossing point: both directions present. */
  mixedSign: boolean;
}

export interface RegionInfoMsg {
  slug: string;
  waterFraction: number;
  zMin: number;
  zMax: number;
}

export interface InitMsg {
  pyodideVersion: string;
  pythonVersion: string;
  numpyVersion: string;
  scipyVersion: string;
}

export type WorkerRequest =
  | {
      id: number;
      type: "init";
      /** Python sources to mount into the Pyodide filesystem. */
      pyFiles: { path: string; text: string }[];
    }
  | {
      id: number;
      type: "loadRegion";
      meta: RegionMeta;
      /** Bed elevation, (ny * nx,) float32, row 0 = south. */
      elevation: Float32Array;
    }
  | {
      id: number;
      type: "run";
      slug: string;
      height: number;
      sourceLonLat: [number, number];
      cableEnds: [[number, number], [number, number]] | null;
    }
  | { id: number; type: "spectrogram"; node: number }
  | {
      id: number;
      type: "fk";
      window?: { u0: number; length: number };
    };

export type WorkerResponse =
  | { type: "result"; id: number; payload: unknown }
  | { type: "error"; id: number; message: string }
  | { type: "progress"; id: number; phase: string; fraction: number };
