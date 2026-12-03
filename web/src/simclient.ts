// Promise-based client for the Pyodide worker (see worker.ts).
//
// One request -> exactly one promise; progress messages during a run are
// routed to an optional callback.  All heavy arrays travel as typed
// arrays and never touch the UI thread except when displayed.

import type {
  FkMsg,
  InitMsg,
  RegionInfoMsg,
  RegionMeta,
  RunResultMsg,
  SpectrogramMsg,
  TtcMsg,
  WorkerRequest,
  WorkerResponse,
} from "./protocol";

export type ProgressFn = (phase: string, fraction: number) => void;

/** The request union minus `id` (distributive, so each variant keeps its
 *  own payload keys). */
type RequestBody = WorkerRequest extends infer R
  ? R extends { id: number }
    ? Omit<R, "id">
    : never
  : never;

interface Pending {
  resolve: (payload: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: ProgressFn;
}

export class SimClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, Pending>();

  constructor() {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      if (msg.type === "progress") {
        this.pending.get(msg.id)?.onProgress?.(msg.phase, msg.fraction);
        return;
      }
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.type === "error") entry.reject(new Error(msg.message));
      else entry.resolve(msg.payload);
    };
    this.worker.onerror = (event) => {
      const err = new Error(event.message || "worker error");
      for (const entry of this.pending.values()) entry.reject(err);
      this.pending.clear();
    };
  }

  private request<T>(
    msg: RequestBody,
    onProgress?: ProgressFn,
  ): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (payload: unknown) => void,
        reject,
        onProgress,
      });
      this.worker.postMessage({ ...msg, id });
    });
  }

  /** Boot Pyodide and mount the Python sources. */
  init(
    pyFiles: { path: string; text: string }[],
    onProgress?: ProgressFn,
  ): Promise<InitMsg> {
    return this.request<InitMsg>({ type: "init", pyFiles }, onProgress);
  }

  /** Build the model region from a pre-exported bathymetry dataset. */
  loadRegion(meta: RegionMeta, elevation: Float32Array): Promise<RegionInfoMsg> {
    return this.request<RegionInfoMsg>({ type: "loadRegion", meta, elevation });
  }

  /** Run one tsunami scenario (seconds of wall time in the worker). */
  run(
    slug: string,
    height: number,
    sourceLonLat: [number, number],
    cableEnds: [[number, number], [number, number]] | null,
    onProgress?: ProgressFn,
  ): Promise<RunResultMsg> {
    return this.request<RunResultMsg>(
      { type: "run", slug, height, sourceLonLat, cableEnds },
      onProgress,
    );
  }

  /** DAS spectrogram at one cable node. */
  spectrogram(node: number): Promise<SpectrogramMsg> {
    return this.request<SpectrogramMsg>({ type: "spectrogram", node });
  }

  /** f-k spectrum of the strain record (whole cable, or a window). */
  fk(window?: { u0: number; length: number }): Promise<FkMsg> {
    return this.request<FkMsg>({ type: "fk", window });
  }

  /** Depth-derived time-to-coast field of the loaded region. */
  ttc(slug: string): Promise<TtcMsg> {
    return this.request<TtcMsg>({ type: "ttc", slug });
  }
}
