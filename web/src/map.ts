// Interactive region map: bathymetry / wave-height canvases, axes,
// colour bar, and the source / cable / pick-point overlays.
//
// The map is a plain canvas (no tile server): the pre-exported
// bathymetry grid is colour-mapped into an offscreen ImageData at grid
// resolution, then scaled up to the canvas with smoothing.  All
// interaction is in *geo* coordinates (lon/lat) so the physics never
// sees pixels.

import { bathyLut, LAND_RGB, lutColor, WAVE_LUT, type Lut } from "./colormaps";
import { TEMPO_LUT } from "./cmocean_luts";
import type { CableGeom, RegionMeta } from "./protocol";

export type MapLayer = "bathymetry" | "wave" | "ttc";
export type MapMode = "source" | "cable";

export interface MapCallbacks {
  /** Click placed the tsunami source (mode "source"). */
  onSource: (lonLat: [number, number]) => void;
  /** Drag drew a straight cable (mode "cable"). */
  onCable: (ends: [[number, number], [number, number]]) => void;
  /** Click selected the nearest cable node (within pick radius). */
  onPick: (node: number) => void;
  /** Hover readout text (lon/lat, depth). */
  onHover: (text: string) => void;
}

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const MARGIN = { left: 58, bottom: 38, top: 14, right: 88 };
const PICK_RADIUS_PX = 14;

export class MapView {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private cb: MapCallbacks;

  private meta: RegionMeta | null = null;
  private elevation: Float32Array | null = null;
  private wet: Uint8Array | null = null;

  private layer: MapLayer = "bathymetry";
  private mode: MapMode = "source";

  private frames: Float32Array | null = null;
  private frameShape: [number, number, number] | null = null;
  private frameIndex = 0;
  /** Colour scale of the wave layer [m]; |eta| >= waveScale saturates. */
  private waveScale = 1;
  /** Depth-derived time-to-coast field [min], (ny * nx,), null until asked. */
  private ttcValues: Float64Array | null = null;
  /** Colour scale of the time-to-coast layer [min]; >= ttcScale saturates. */
  private ttcScale = 1;
  /** Displayed bed-elevation range [m]; null = the region's own range. */
  private zRange: [number, number] | null = null;

  private source: [number, number] | null = null;
  private cableEnds: [[number, number], [number, number]] | null = null;
  private cableGeom: CableGeom | null = null;
  private pickNode: number | null = null;
  /** Node used by the coastal-warning panel (marked ▲ along the cable). */
  private warningNode: number | null = null;
  /** Cable stretch [m] currently analysed by the f-k view, if any. */
  private fkWindow: { u0: number; length: number } | null = null;

  private dragFrom: { px: number; py: number; lonLat: [number, number] } | null =
    null;
  private dragTo: { px: number; py: number } | null = null;

  private offscreen: HTMLCanvasElement;
  private offCtx: CanvasRenderingContext2D;
  private image: ImageData | null = null;
  private imageLut: Lut | null = null;
  private imageLayer: MapLayer | null = null;
  private imageFrame = -1;
  private bathyLutCache: Lut | null = null;

  constructor(canvas: HTMLCanvasElement, callbacks: MapCallbacks) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
    this.cb = callbacks;
    this.offscreen = document.createElement("canvas");
    this.offCtx = this.offscreen.getContext("2d")!;

    canvas.addEventListener("pointerdown", (e) => this.onPointerDown(e));
    canvas.addEventListener("pointermove", (e) => this.onPointerMove(e));
    canvas.addEventListener("pointerup", (e) => this.onPointerUp(e));
    canvas.addEventListener("pointerleave", () => {
      this.dragFrom = null;
      this.dragTo = null;
      this.render();
    });
    new ResizeObserver(() => this.render()).observe(canvas);
  }

  // ------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------

  setRegion(meta: RegionMeta, elevation: Float32Array, wet: Uint8Array): void {
    this.meta = meta;
    this.elevation = elevation;
    this.wet = wet;
    this.frames = null;
    this.frameShape = null;
    this.frameIndex = 0;
    this.cableEnds = null;
    this.cableGeom = null;
    this.pickNode = null;
    this.warningNode = null;
    this.fkWindow = null;
    this.ttcValues = null;
    this.zRange = null;
    this.image = null;
    this.bathyLutCache = bathyLut(meta.z_min, meta.z_max);
    this.render();
  }

  setLayer(layer: MapLayer): void {
    this.layer = layer;
    this.render();
  }

  setMode(mode: MapMode): void {
    this.mode = mode;
    this.canvas.style.cursor = mode === "cable" ? "crosshair" : "pointer";
    this.render();
  }

  setRun(
    frames: Float32Array,
    shape: [number, number, number],
    waveScale: number,
  ): void {
    this.frames = frames;
    this.frameShape = shape;
    this.waveScale = waveScale > 0 ? waveScale : 1;
    this.frameIndex = 0;
    this.image = null; // wave images rebuild per frame
    this.render();
  }

  setFrame(index: number): void {
    if (!this.frameShape) return;
    const n = this.frameShape[0];
    this.frameIndex = Math.max(0, Math.min(n - 1, index));
    this.render();
  }

  setSource(lonLat: [number, number] | null): void {
    this.source = lonLat;
    this.render();
  }

  setCableEnds(
    ends: [[number, number], [number, number]] | null,
  ): void {
    this.cableEnds = ends;
    this.render();
  }

  /** Snapped cable geometry after a run (drives the pick interaction). */
  setCableGeom(geom: CableGeom | null): void {
    this.cableGeom = geom;
    this.render();
  }

  setPickNode(node: number | null): void {
    this.pickNode = node;
    this.render();
  }

  /** Node used by the coastal-warning panel (drawn ▲ along the cable). */
  setWarningNode(node: number | null): void {
    this.warningNode = node;
    this.render();
  }

  /** Colour scale of the wave layer [m] (clamped away from zero). */
  setWaveScale(scale: number): void {
    this.waveScale = scale > 0 ? scale : 1e-6;
    this.image = null;
    this.render();
  }

  /** Displayed bed-elevation range [m] (null = the region's own range). */
  setZRange(range: [number, number] | null): void {
    this.zRange = range && range[1] > range[0] ? range : null;
    this.bathyLutCache = bathyLut(
      this.zRange ? this.zRange[0] : this.meta!.z_min,
      this.zRange ? this.zRange[1] : this.meta!.z_max,
    );
    this.image = null;
    this.render();
  }

  /** Depth-derived time-to-coast field [min]; scale starts at its maximum. */
  setTtc(values: Float64Array, scaleMax: number): void {
    this.ttcValues = values;
    this.ttcScale = scaleMax > 0 ? scaleMax : 1;
    this.image = null;
    this.render();
  }

  /** Colour scale of the time-to-coast layer [min] (clamped away from zero). */
  setTtcScale(scale: number): void {
    this.ttcScale = scale > 0 ? scale : 1e-6;
    this.image = null;
    this.render();
  }

  /** Cable stretch [m] the f-k view analyses (highlighted on the map). */
  setFkWindow(win: { u0: number; length: number } | null): void {
    this.fkWindow = win;
    this.render();
  }

  // ------------------------------------------------------------------
  // Projection (geo <-> canvas pixels)
  // ------------------------------------------------------------------

  private rect(): Rect {
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    const meta = this.meta!;
    const aspect =
      (meta.dx_m * meta.nx) / (meta.dy_m * meta.ny); // true metric aspect
    let rw = w - MARGIN.left - MARGIN.right;
    let rh = h - MARGIN.top - MARGIN.bottom;
    if (rw / rh > aspect) rw = rh * aspect;
    else rh = rw / aspect;
    return {
      x: MARGIN.left + (w - MARGIN.left - MARGIN.right - rw) / 2,
      y: MARGIN.top + (h - MARGIN.top - MARGIN.bottom - rh) / 2,
      w: rw,
      h: rh,
    };
  }

  private geoToPixel(lon: number, lat: number): { x: number; y: number } {
    const meta = this.meta!;
    const r = this.rect();
    return {
      x: r.x + ((lon - meta.lon[0]) / (meta.lon[1] - meta.lon[0])) * r.w,
      y: r.y + ((meta.lat[1] - lat) / (meta.lat[1] - meta.lat[0])) * r.h,
    };
  }

  private pixelToGeo(px: number, py: number): [number, number] {
    const meta = this.meta!;
    const r = this.rect();
    return [
      meta.lon[0] + ((px - r.x) / r.w) * (meta.lon[1] - meta.lon[0]),
      meta.lat[1] - ((py - r.y) / r.h) * (meta.lat[1] - meta.lat[0]),
    ];
  }

  // ------------------------------------------------------------------
  // Rendering
  // ------------------------------------------------------------------

  private buildImage(): void {
    const meta = this.meta!;
    const ny = meta.ny;
    const nx = meta.nx;
    if (
      this.image &&
      this.imageLayer === this.layer &&
      // Only the wave layer depends on the playback frame.
      (this.layer !== "wave" || this.imageFrame === this.frameIndex)
    ) {
      return;
    }
    this.offscreen.width = nx;
    this.offscreen.height = ny;
    if (!this.image || this.image.width !== nx || this.image.height !== ny) {
      this.image = this.offCtx.createImageData(nx, ny);
    }
    const data = this.image.data;
    const wet = this.wet!;
    const elev = this.elevation!;
    const wave = this.layer === "wave" && this.frames !== null;
    const ttc = this.layer === "ttc" && this.ttcValues !== null;
    const lut: Lut = wave
      ? WAVE_LUT
      : ttc
        ? TEMPO_LUT
        : this.bathyLutCache!;
    const zMin = this.zRange ? this.zRange[0] : meta.z_min;
    const zMax = this.zRange ? this.zRange[1] : meta.z_max;
    const frameOffset =
      wave && this.frameShape
        ? this.frameIndex * nx * ny
        : 0;

    for (let row = 0; row < ny; row++) {
      // ImageData row 0 is the *north* edge; grid row 0 is the south.
      const gridRow = ny - 1 - row;
      for (let col = 0; col < nx; col++) {
        const g = gridRow * nx + col;
        const p = (row * nx + col) * 4;
        let rgb: [number, number, number];
        if (wave) {
          if (wet[g]) {
            const t = 0.5 + 0.5 * this.frames![frameOffset + g] / this.waveScale;
            rgb = lutColor(lut, Math.max(0, Math.min(1, t)));
          } else {
            rgb = LAND_RGB;
          }
        } else if (ttc) {
          const t = this.ttcValues![g];
          if (wet[g] && Number.isFinite(t)) {
            rgb = lutColor(lut, Math.max(0, Math.min(1, t / this.ttcScale)));
          } else {
            rgb = LAND_RGB;
          }
        } else {
          const t = (elev[g] - zMin) / (zMax - zMin);
          rgb = lutColor(lut, Math.max(0, Math.min(1, t)));
        }
        data[p] = rgb[0];
        data[p + 1] = rgb[1];
        data[p + 2] = rgb[2];
        data[p + 3] = 255;
      }
    }
    this.offCtx.putImageData(this.image, 0, 0);
    this.imageLayer = this.layer;
    this.imageFrame = this.frameIndex;
    this.imageLut = lut;
  }

  render(): void {
    if (!this.meta) return;
    const dpr = window.devicePixelRatio || 1;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (w === 0 || h === 0) return;
    if (this.canvas.width !== w * dpr || this.canvas.height !== h * dpr) {
      this.canvas.width = w * dpr;
      this.canvas.height = h * dpr;
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    this.buildImage();
    const r = this.rect();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(this.offscreen, r.x, r.y, r.w, r.h);

    this.drawGrid(ctx, r);
    this.drawOverlays(ctx);
    this.drawAxes(ctx, r);
    this.drawColorbar(ctx);
  }

  private drawGrid(ctx: CanvasRenderingContext2D, r: Rect): void {
    const meta = this.meta!;
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.25)";
    ctx.lineWidth = 1;
    for (const lon of this.ticks(meta.lon[0], meta.lon[1], 4)) {
      const p = this.geoToPixel(lon, meta.lat[0]);
      ctx.beginPath();
      ctx.moveTo(p.x, r.y);
      ctx.lineTo(p.x, r.y + r.h);
      ctx.stroke();
    }
    for (const lat of this.ticks(meta.lat[0], meta.lat[1], 4)) {
      const p = this.geoToPixel(meta.lon[0], lat);
      ctx.beginPath();
      ctx.moveTo(r.x, p.y);
      ctx.lineTo(r.x + r.w, p.y);
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawAxes(ctx: CanvasRenderingContext2D, r: Rect): void {
    const meta = this.meta!;
    ctx.save();
    ctx.fillStyle = "#333";
    ctx.strokeStyle = "#333";
    ctx.font = "12px system-ui, sans-serif";
    ctx.lineWidth = 1;
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const lon of this.ticks(meta.lon[0], meta.lon[1], 4)) {
      const p = this.geoToPixel(lon, meta.lat[0]);
      ctx.fillText(this.fmtLon(lon), p.x, r.y + r.h + 6);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const lat of this.ticks(meta.lat[0], meta.lat[1], 4)) {
      const p = this.geoToPixel(meta.lon[0], lat);
      ctx.fillText(this.fmtLat(lat), r.x - 6, p.y);
    }
    ctx.restore();
  }

  private drawColorbar(ctx: CanvasRenderingContext2D): void {
    const meta = this.meta!;
    const lut = this.imageLut ?? this.bathyLutCache!;
    const r = this.rect();
    const barX = r.x + r.w + 18;
    const barW = 14;
    for (let py = 0; py < r.h; py++) {
      const t = 1 - py / r.h;
      const rgb = lutColor(lut, t);
      ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      ctx.fillRect(barX, r.y + py, barW, 1);
    }
    ctx.strokeStyle = "#333";
    ctx.strokeRect(barX, r.y, barW, r.h);
    ctx.fillStyle = "#333";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    if (this.layer === "wave" && this.frames) {
      ctx.fillText(`+${this.waveScale.toFixed(2)} m`, barX + barW + 5, r.y + 6);
      ctx.fillText(`-${this.waveScale.toFixed(2)} m`, barX + barW + 5, r.y + r.h - 6);
      ctx.fillText("η", barX + barW + 5, r.y + r.h / 2);
    } else if (this.layer === "ttc" && this.ttcValues) {
      ctx.fillText(`${Math.round(this.ttcScale)} min`, barX + barW + 5, r.y + 6);
      ctx.fillText("0 min", barX + barW + 5, r.y + r.h - 6);
      ctx.fillText("T_coast", barX + barW + 5, r.y + r.h / 2);
    } else {
      const zMin = this.zRange ? this.zRange[0] : meta.z_min;
      const zMax = this.zRange ? this.zRange[1] : meta.z_max;
      ctx.fillText(`${Math.round(zMax)} m`, barX + barW + 5, r.y + 6);
      ctx.fillText(`${Math.round(zMin)} m`, barX + barW + 5, r.y + r.h - 6);
      ctx.fillText("bed", barX + barW + 5, r.y + r.h / 2);
    }
  }

  private drawOverlays(ctx: CanvasRenderingContext2D): void {
    // Cable: the snapped node chain after a run, else the drawn line.
    if (this.cableGeom) {
      ctx.save();
      ctx.strokeStyle = "#ffd23f";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let i = 0; i < this.cableGeom.n; i++) {
        const p = this.geoToPixel(this.cableGeom.lon[i], this.cableGeom.lat[i]);
        if (i === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      }
      ctx.stroke();
      // The stretch the f-k view analyses, as a contrasting overlay.
      if (this.fkWindow) {
        const { u0, length } = this.fkWindow;
        ctx.strokeStyle = "#ff3b30";
        ctx.lineWidth = 5;
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < this.cableGeom.n; i++) {
          const u = this.cableGeom.u[i];
          if (u < u0 - 1e-6 || u > u0 + length + 1e-6) {
            started = false;
            continue;
          }
          const p = this.geoToPixel(
            this.cableGeom.lon[i],
            this.cableGeom.lat[i],
          );
          if (started) ctx.lineTo(p.x, p.y);
          else {
            ctx.moveTo(p.x, p.y);
            started = true;
          }
        }
        ctx.stroke();
      }
      for (const i of [0, this.cableGeom.n - 1]) {
        const p = this.geoToPixel(this.cableGeom.lon[i], this.cableGeom.lat[i]);
        ctx.fillStyle = "#ffd23f";
        ctx.fillRect(p.x - 4, p.y - 4, 8, 8);
      }
      ctx.restore();
    } else if (this.cableEnds) {
      const a = this.geoToPixel(...this.cableEnds[0]);
      const b = this.geoToPixel(...this.cableEnds[1]);
      ctx.save();
      ctx.strokeStyle = "#ffd23f";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([8, 5]);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const p of [a, b]) {
        ctx.fillStyle = "#ffd23f";
        ctx.fillRect(p.x - 4, p.y - 4, 8, 8);
      }
      ctx.restore();
    }

    // Cable preview while dragging in cable mode.
    if (this.mode === "cable" && this.dragFrom && this.dragTo) {
      ctx.save();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(this.dragFrom.px, this.dragFrom.py);
      ctx.lineTo(this.dragTo.px, this.dragTo.py);
      ctx.stroke();
      ctx.restore();
    }

    // Selected analysis point.
    if (this.pickNode !== null && this.cableGeom) {
      const i = Math.max(
        0,
        Math.min(this.cableGeom.n - 1, this.pickNode),
      );
      const p = this.geoToPixel(this.cableGeom.lon[i], this.cableGeom.lat[i]);
      ctx.save();
      ctx.fillStyle = "#fff";
      ctx.strokeStyle = "#111";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Coastal-warning node: the ▲ shown in the warning panel.
    if (this.warningNode !== null && this.cableGeom) {
      const i = Math.max(
        0,
        Math.min(this.cableGeom.n - 1, this.warningNode),
      );
      const p = this.geoToPixel(this.cableGeom.lon[i], this.cableGeom.lat[i]);
      ctx.save();
      ctx.fillStyle = "#e8590c";
      ctx.strokeStyle = "#111";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y - 11);
      ctx.lineTo(p.x + 9, p.y + 6);
      ctx.lineTo(p.x - 9, p.y + 6);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Tsunami source: a crosshair target.
    if (this.source) {
      const p = this.geoToPixel(this.source[0], this.source[1]);
      ctx.save();
      ctx.strokeStyle = "#d40000";
      ctx.fillStyle = "#d40000";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(p.x - 16, p.y);
      ctx.lineTo(p.x + 16, p.y);
      ctx.moveTo(p.x, p.y - 16);
      ctx.lineTo(p.x, p.y + 16);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // ------------------------------------------------------------------
  // Interaction
  // ------------------------------------------------------------------

  private canvasPoint(e: PointerEvent): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  private onPointerDown(e: PointerEvent): void {
    const p = this.canvasPoint(e);
    this.dragFrom = {
      px: p.x,
      py: p.y,
      lonLat: this.pixelToGeo(p.x, p.y),
    };
    this.dragTo = null;
    this.canvas.setPointerCapture(e.pointerId);
  }

  private onPointerMove(e: PointerEvent): void {
    const p = this.canvasPoint(e);
    if (this.dragFrom && this.mode === "cable") {
      this.dragTo = { px: p.x, py: p.y };
      this.render();
      return;
    }
    // Hover readout.
    const r = this.rect();
    if (p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h) {
      const [lon, lat] = this.pixelToGeo(p.x, p.y);
      const meta = this.meta!;
      const col = Math.round(
        ((lon - meta.lon[0]) / (meta.lon[1] - meta.lon[0])) * (meta.nx - 1),
      );
      const row = Math.round(
        ((lat - meta.lat[0]) / (meta.lat[1] - meta.lat[0])) * (meta.ny - 1),
      );
      let text = `${this.fmtLon(lon)}  ${this.fmtLat(lat)}`;
      if (
        row >= 0 &&
        row < meta.ny &&
        col >= 0 &&
        col < meta.nx &&
        this.elevation &&
        this.wet
      ) {
        const g = row * meta.nx + col;
        text += this.wet[g]
          ? `  depth ${(Math.abs(this.elevation[g]) / 1000).toFixed(2)} km`
          : `  land (${Math.round(this.elevation[g])} m)`;
      }
      this.cb.onHover(text);
    }
  }

  private onPointerUp(e: PointerEvent): void {
    const p = this.canvasPoint(e);
    const from = this.dragFrom;
    this.dragFrom = null;
    this.dragTo = null;
    if (!from) return;

    if (this.mode === "cable") {
      const moved = Math.hypot(p.x - from.px, p.y - from.py);
      if (moved > 6) {
        this.cb.onCable([from.lonLat, this.pixelToGeo(p.x, p.y)]);
      }
      this.render();
      return;
    }

    // Source / pick mode: a click near the cable selects a node,
    // anywhere else places (and runs) the tsunami source.
    const node = this.nearestCableNode(p.x, p.y);
    if (node >= 0) {
      this.cb.onPick(node);
    } else {
      this.cb.onSource(this.pixelToGeo(p.x, p.y));
    }
    this.render();
  }

  private nearestCableNode(px: number, py: number): number {
    if (!this.cableGeom) return -1;
    let best = -1;
    let bestD = PICK_RADIUS_PX;
    for (let i = 0; i < this.cableGeom.n; i++) {
      const p = this.geoToPixel(this.cableGeom.lon[i], this.cableGeom.lat[i]);
      const d = Math.hypot(p.x - px, p.y - py);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }

  // ------------------------------------------------------------------
  // Formatting helpers
  // ------------------------------------------------------------------

  private ticks(lo: number, hi: number, n: number): number[] {
    const span = hi - lo;
    const raw = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
    const out: number[] = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
      out.push(Math.round(v / step) * step);
    }
    return out;
  }

  private fmtLon(lon: number): string {
    return `${Math.abs(lon).toFixed(1)}°${lon < 0 ? "W" : "E"}`;
  }

  private fmtLat(lat: number): string {
    return `${Math.abs(lat).toFixed(1)}°${lat < 0 ? "S" : "N"}`;
  }
}
