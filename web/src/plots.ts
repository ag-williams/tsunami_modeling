// Heatmap canvas for the two DAS views: the cable-point spectrogram
// and the cable-wide f-k spectrum.  Values are normalised power in
// [0, 1] (P/P_max) and are drawn with a cmocean LUT (cm.speed for the
// spectrogram, cm.tempo for the f-k view; see web/src/cmocean_luts.ts).

import { lutColor, POWER_LUT, type Lut } from "./colormaps";

export interface HeatmapData {
  x: Float64Array; // (nX,) monotonic
  y: Float64Array; // (nY,) monotonic
  values: Float64Array; // (nY * nX,) row-major: values[j * nX + i]
  xLabel: string;
  yLabel: string;
  xFormat: (v: number) => string;
  yFormat: (v: number) => string;
  /** Optional axis windows: only this part of the grid is drawn. */
  xRange?: [number, number];
  yRange?: [number, number];
  /** Optional guide polyline in data coordinates (drawn dashed). */
  line?: { x: number[]; y: number[] };
  /** Optional short notes drawn inside the plot, one per corner. */
  notes?: { text: string; corner: "tl" | "tr" | "bl" | "br" }[];
}

const MARGIN = { left: 74, bottom: 42, top: 12, right: 76 };

export class HeatmapPlot {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private offscreen = document.createElement("canvas");
  private data: HeatmapData | null = null;
  private placeholder = "No data yet";

  constructor(canvas: HTMLCanvasElement, private lut: Lut = POWER_LUT) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.redraw()).observe(canvas);
  }

  setPlaceholder(text: string): void {
    this.placeholder = text;
    this.data = null; // drop any previous simulation's grid
    this.redraw();
  }

  draw(data: HeatmapData): void {
    this.data = data;
    this.redraw();
  }

  private redraw(): void {
    const canvas = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const data = this.data;
    if (!data) {
      ctx.fillStyle = "#888";
      ctx.font = "13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(this.placeholder, w / 2, h / 2);
      return;
    }

    const px = MARGIN.left;
    const py = MARGIN.top;
    const pw = Math.max(10, w - MARGIN.left - MARGIN.right);
    const ph = Math.max(10, h - MARGIN.top - MARGIN.bottom);

    // -- data extents and the (optional) displayed window ---------------
    const nX = data.x.length;
    const nY = data.y.length;
    const x0 = Math.min(data.x[0], data.x[nX - 1]);
    const x1 = Math.max(data.x[0], data.x[nX - 1]);
    const y0 = Math.min(data.y[0], data.y[nY - 1]);
    const y1 = Math.max(data.y[0], data.y[nY - 1]);
    const clamp = (range: [number, number] | undefined, lo: number, hi: number): [number, number] => {
      if (!range) return [lo, hi];
      const a = Math.max(lo, Math.min(range[0], range[1]));
      const b = Math.min(hi, Math.max(range[0], range[1]));
      return b > a ? [a, b] : [lo, hi];
    };
    const [xMin, xMax] = clamp(data.xRange, x0, x1);
    const [yMin, yMax] = clamp(data.yRange, y0, y1);

    // -- the heatmap, grid-resolution ImageData scaled to the plot box --
    this.offscreen.width = nX;
    this.offscreen.height = nY;
    const octx = this.offscreen.getContext("2d")!;
    const img = octx.createImageData(nX, nY);
    for (let row = 0; row < nY; row++) {
      // ImageData row 0 is the top = largest y (arrays ascend in y).
      const j = nY - 1 - row;
      for (let i = 0; i < nX; i++) {
        const t = Math.max(0, Math.min(1, data.values[j * nX + i]));
        const rgb = lutColor(this.lut, t);
        const p = (row * nX + i) * 4;
        img.data[p] = rgb[0];
        img.data[p + 1] = rgb[1];
        img.data[p + 2] = rgb[2];
        img.data[p + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    // Draw just the [xMin..xMax] x [yMin..yMax] window of the grid: the
    // source rectangle is fractional (bin edges need not align with the
    // requested limits), so the window maps exactly onto the plot box.
    const sx0 = ((xMin - x0) / (x1 - x0)) * nX;
    const sx1 = ((xMax - x0) / (x1 - x0)) * nX;
    const sy0 = ((y1 - yMax) / (y1 - y0)) * nY;
    const sy1 = ((y1 - yMin) / (y1 - y0)) * nY;
    ctx.drawImage(this.offscreen, sx0, sy0, sx1 - sx0, sy1 - sy0, px, py, pw, ph);

    // -- axes, ticks, labels -------------------------------------------
    ctx.strokeStyle = "#333";
    ctx.fillStyle = "#333";
    ctx.lineWidth = 1;
    ctx.strokeRect(px, py, pw, ph);
    ctx.font = "11px system-ui, sans-serif";

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of niceTicks(xMin, xMax, 5)) {
      const x = px + ((v - xMin) / (xMax - xMin)) * pw;
      ctx.beginPath();
      ctx.moveTo(x, py + ph);
      ctx.lineTo(x, py + ph + 4);
      ctx.stroke();
      ctx.fillText(data.xFormat(v), x, py + ph + 8);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of niceTicks(yMin, yMax, 4)) {
      const y = py + ph - ((v - yMin) / (yMax - yMin)) * ph;
      ctx.beginPath();
      ctx.moveTo(px - 4, y);
      ctx.lineTo(px, y);
      ctx.stroke();
      ctx.fillText(data.yFormat(v), px - 8, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText(data.xLabel, px + pw / 2, h - 2);
    ctx.save();
    ctx.translate(12, py + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(data.yLabel, 0, 0);
    ctx.restore();

    // -- optional guide polyline (e.g. the expected f-k locus) ----------
    if (data.line && data.line.x.length > 1) {
      const toPx = (v: number): number =>
        px + ((v - xMin) / (xMax - xMin)) * pw;
      const toPy = (v: number): number =>
        py + ph - ((v - yMin) / (yMax - yMin)) * ph;
      ctx.save();
      ctx.beginPath();
      ctx.rect(px, py, pw, ph);
      ctx.clip();
      for (const [style, width] of [
        ["rgba(0,0,0,0.45)", 3.5],
        ["rgba(255,255,255,0.95)", 1.5],
      ] as const) {
        ctx.beginPath();
        ctx.moveTo(toPx(data.line.x[0]), toPy(data.line.y[0]));
        for (let i = 1; i < data.line.x.length; i++) {
          ctx.lineTo(toPx(data.line.x[i]), toPy(data.line.y[i]));
        }
        ctx.strokeStyle = style;
        ctx.lineWidth = width;
        ctx.setLineDash([7, 5]);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.restore();
    }

    // -- optional corner notes (e.g. the k-sign direction convention) ---
    if (data.notes) {
      ctx.font = "11px system-ui, sans-serif";
      for (const note of data.notes) {
        const w = ctx.measureText(note.text).width;
        const pad = 3;
        const top = note.corner === "tl" || note.corner === "tr";
        const left = note.corner === "tl" || note.corner === "bl";
        const nx = left ? px + 6 : px + pw - 6 - w - 2 * pad;
        const ny = top ? py + 6 : py + ph - 6;
        ctx.fillStyle = "rgba(255,255,255,0.78)";
        ctx.fillRect(nx - pad, top ? ny - pad : ny - 13 - pad,
          w + 2 * pad, 13 + 2 * pad);
        ctx.fillStyle = "#222";
        ctx.textAlign = "left";
        ctx.textBaseline = top ? "top" : "bottom";
        ctx.fillText(note.text, nx, ny);
      }
    }

    // -- normalised-power colour bar ------------------------------------
    const barX = px + pw + 18;
    const barW = 12;
    for (let sy = 0; sy < ph; sy++) {
      const t = 1 - sy / ph;
      const rgb = lutColor(this.lut, t);
      ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      ctx.fillRect(barX, py + sy, barW, 1);
    }
    ctx.strokeStyle = "#333";
    ctx.strokeRect(barX, py, barW, ph);
    ctx.fillStyle = "#333";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("1", barX + barW + 4, py + 5);
    ctx.fillText("0", barX + barW + 4, py + ph - 5);
    ctx.save();
    ctx.translate(barX + barW + 26, py + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("P / P max", 0, 0);
    ctx.restore();
  }
}

export interface LineSeries {
  /** (n,) values aligned with the shared x; NaN draws a gap. */
  y: Float64Array;
  label: string;
  color: string;
}

export interface LineData {
  /** (n,) shared, monotonic x. */
  x: Float64Array;
  series: LineSeries[];
  xLabel: string;
  yLabel: string;
  xFormat: (v: number) => string;
  yFormat: (v: number) => string;
  /** Draw a dashed zero reference line (e.g. for signed errors). */
  zeroLine?: boolean;
}

/** Small multi-series line chart (e.g. per-node prediction error). */
export class LinePlot {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private data: LineData | null = null;
  private placeholder = "No data yet";

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.redraw()).observe(canvas);
  }

  setPlaceholder(text: string): void {
    this.placeholder = text;
    this.data = null; // drop any previous simulation's series
    this.redraw();
  }

  draw(data: LineData): void {
    this.data = data;
    this.redraw();
  }

  private redraw(): void {
    const canvas = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const data = this.data;
    if (!data) {
      ctx.fillStyle = "#888";
      ctx.font = "13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(this.placeholder, w / 2, h / 2);
      return;
    }

    const px = MARGIN.left;
    const py = MARGIN.top;
    const pw = Math.max(10, w - MARGIN.left - MARGIN.right);
    const ph = Math.max(10, h - MARGIN.top - MARGIN.bottom);

    // -- extents (ignore NaN gaps) -------------------------------------
    const finite = (v: number): boolean => Number.isFinite(v);
    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    for (const v of data.x) {
      if (finite(v)) {
        x0 = Math.min(x0, v);
        x1 = Math.max(x1, v);
      }
    }
    for (const s of data.series) {
      for (const v of s.y) {
        if (finite(v)) {
          y0 = Math.min(y0, v);
          y1 = Math.max(y1, v);
        }
      }
    }
    if (data.zeroLine) {
      y0 = Math.min(y0, 0);
      y1 = Math.max(y1, 0);
    }
    if (!(x1 > x0)) {
      x0 = 0;
      x1 = 1;
    }
    if (!(y1 > y0)) {
      y0 -= 1;
      y1 += 1;
    }
    const pad = 0.06 * (y1 - y0);
    y0 -= pad;
    y1 += pad;

    const toPx = (v: number): number => px + ((v - x0) / (x1 - x0)) * pw;
    const toPy = (v: number): number =>
      py + ph - ((v - y0) / (y1 - y0)) * ph;

    // -- axes, ticks ---------------------------------------------------
    ctx.strokeStyle = "#333";
    ctx.fillStyle = "#333";
    ctx.lineWidth = 1;
    ctx.strokeRect(px, py, pw, ph);
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of niceTicks(x0, x1, 5)) {
      const x = toPx(v);
      ctx.beginPath();
      ctx.moveTo(x, py + ph);
      ctx.lineTo(x, py + ph + 4);
      ctx.stroke();
      ctx.fillText(data.xFormat(v), x, py + ph + 8);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of niceTicks(y0, y1, 4)) {
      const y = toPy(v);
      ctx.beginPath();
      ctx.moveTo(px - 4, y);
      ctx.lineTo(px, y);
      ctx.stroke();
      ctx.fillText(data.yFormat(v), px - 8, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText(data.xLabel, px + pw / 2, h - 2);
    ctx.save();
    ctx.translate(12, py + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(data.yLabel, 0, 0);
    ctx.restore();

    // -- zero reference -------------------------------------------------
    if (data.zeroLine && y0 < 0 && y1 > 0) {
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "rgba(0,0,0,0.45)";
      const y = toPy(0);
      ctx.beginPath();
      ctx.moveTo(px, y);
      ctx.lineTo(px + pw, y);
      ctx.stroke();
      ctx.restore();
    }

    // -- series ---------------------------------------------------------
    for (const s of data.series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let drawing = false;
      for (let i = 0; i < data.x.length; i++) {
        const v = s.y[i];
        if (!finite(v) || !finite(data.x[i])) {
          drawing = false;
          continue;
        }
        const x = toPx(data.x[i]);
        const y = toPy(v);
        if (drawing) ctx.lineTo(x, y);
        else {
          ctx.moveTo(x, y);
          drawing = true;
        }
      }
      ctx.stroke();
    }

    // -- legend ---------------------------------------------------------
    ctx.font = "11px system-ui, sans-serif";
    let ly = py + 8;
    for (const s of data.series) {
      ctx.fillStyle = s.color;
      ctx.fillRect(px + 8, ly - 4, 14, 3);
      ctx.fillStyle = "#222";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(s.label, px + 27, ly - 8);
      ly += 16;
    }
  }
}

function niceTicks(lo: number, hi: number, n: number): number[] {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const raw = span / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) {
    out.push(Math.round(v / step) * step);
  }
  return out;
}
