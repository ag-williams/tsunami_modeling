// Heatmap canvas for the two DAS views: the cable-point spectrogram
// and the cable-wide f-k spectrum.  Values are normalised power in
// [0, 1] (P/P_max) and are drawn with the viridis-like POWER_LUT.

import { lutColor, POWER_LUT } from "./colormaps";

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
}

const MARGIN = { left: 74, bottom: 42, top: 12, right: 76 };

export class HeatmapPlot {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private offscreen = document.createElement("canvas");
  private data: HeatmapData | null = null;
  private placeholder = "No data yet";

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.redraw()).observe(canvas);
  }

  setPlaceholder(text: string): void {
    this.placeholder = text;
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
        const rgb = lutColor(POWER_LUT, t);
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

    // -- normalised-power colour bar ------------------------------------
    const barX = px + pw + 18;
    const barW = 12;
    for (let sy = 0; sy < ph; sy++) {
      const t = 1 - sy / ph;
      const rgb = lutColor(POWER_LUT, t);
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
