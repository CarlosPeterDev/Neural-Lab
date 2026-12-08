import { useCanvas } from './canvas';

/** Matrix view. Signed matrices use the positive/negative colours; others a single ramp. */
export function Heatmap({ rows, cols, values, signed, size = 160 }: { rows: number; cols: number; values: number[]; signed: boolean; size?: number }) {
  const cell = size / Math.max(rows, cols);
  const { ref } = useCanvas((g, w, h, c) => {
    let max = 1e-12, min = Infinity;
    for (const v of values) { max = Math.max(max, Math.abs(v)); min = Math.min(min, v); }
    const cw = w / cols, ch = h / rows;
    for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) {
      const v = values[r * cols + k];
      g.globalAlpha = 1; g.fillStyle = c.grid; g.fillRect(k * cw, r * ch, cw - 0.5, ch - 0.5);
      g.globalAlpha = signed ? Math.abs(v) / max : (v - Math.min(0, min)) / (max - Math.min(0, min));
      g.fillStyle = signed ? (v >= 0 ? c.pos : c.neg) : c.accent;
      g.fillRect(k * cw, r * ch, cw - 0.5, ch - 0.5);
    }
    g.globalAlpha = 1;
  });
  return <canvas ref={ref} style={{ width: cell * cols, height: cell * rows, maxWidth: '100%' }} role="img" aria-label="heatmap" />;
}
