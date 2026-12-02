// Colour look-up tables for the map and the DAS heatmaps.
//
// Each LUT is a flat Uint8Array of 256 x 3 RGB entries built by
// piecewise-linear interpolation of a few colour stops, and indexed by
// a normalised value t in [0, 1] (NaN -> transparent-ish grey).

export type Lut = Uint8Array; // length 768, entries [r, g, b] x 256

function hex(s: string): [number, number, number] {
  const n = parseInt(s.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function makeLut(stops: [number, string][]): Lut {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let lo = stops[0];
    let hi = stops[stops.length - 1];
    for (let s = 0; s < stops.length - 1; s++) {
      if (t >= stops[s][0] && t <= stops[s + 1][0]) {
        lo = stops[s];
        hi = stops[s + 1];
        break;
      }
    }
    const span = hi[0] - lo[0] || 1;
    const f = Math.min(1, Math.max(0, (t - lo[0]) / span));
    const a = hex(lo[1]);
    const b = hex(hi[1]);
    lut[i * 3 + 0] = Math.round(a[0] + (b[0] - a[0]) * f);
    lut[i * 3 + 1] = Math.round(a[1] + (b[1] - a[1]) * f);
    lut[i * 3 + 2] = Math.round(a[2] + (b[2] - a[2]) * f);
  }
  return lut;
}

/** Colour of LUT at t in [0, 1] as [r, g, b]. */
export function lutColor(lut: Lut, t: number): [number, number, number] {
  const i = Math.max(0, Math.min(255, Math.round(t * 255))) * 3;
  return [lut[i], lut[i + 1], lut[i + 2]];
}

/**
 * Bathymetry: deep navy -> mid blue -> shallow cyan at sea level, then
 * coastal tan -> hill brown -> snow white for land.  The split point
 * ``seaT`` is the normalised position of z = 0 for the region's
 * [zMin, zMax] elevation range.
 */
export function bathyLut(zMin: number, zMax: number): Lut {
  const seaT = Math.min(0.95, Math.max(0.05, -zMin / (zMax - zMin)));
  return makeLut([
    [0.0, "#04204f"],
    [seaT * 0.55, "#14549c"],
    [seaT * 0.92, "#59b6d8"],
    [seaT, "#bfe8ef"],
    [Math.min(1, seaT + 0.02), "#d8c9a0"],
    [Math.min(1, seaT + (1 - seaT) * 0.55), "#8a7248"],
    [1.0, "#f5f0e6"],
  ]);
}

/** Diverging wave-height scale: blue (trough) - white - red (crest). */
export const WAVE_LUT: Lut = makeLut([
  [0.0, "#2166ac"],
  [0.25, "#67a9cf"],
  [0.5, "#f4f4f4"],
  [0.75, "#ef8a62"],
  [1.0, "#b2182b"],
]);

/** Default heatmap power scale (viridis-like); the DAS views use the
 *  cmocean tables in web/src/cmocean_luts.ts (cm.speed / cm.tempo). */
export const POWER_LUT: Lut = makeLut([
  [0.0, "#440154"],
  [0.25, "#3b528b"],
  [0.5, "#21918c"],
  [0.75, "#5ec962"],
  [1.0, "#fde725"],
]);

/** Land / nodata cell colour for wave-height maps. */
export const LAND_RGB: [number, number, number] = [228, 224, 216];
