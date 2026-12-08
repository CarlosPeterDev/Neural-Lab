import { fmt, useCanvas } from './canvas';

export function Histogram({ title, values, bins = 24, color = 1, height = 100 }: { title: string; values: number[]; bins?: number; color?: number; height?: number }) {
  let lo = Infinity, hi = -Infinity, mean = 0;
  for (const v of values) { lo = Math.min(lo, v); hi = Math.max(hi, v); mean += v / values.length; }
  if (!values.length) { lo = 0; hi = 1; }
  if (hi === lo) { lo -= 0.5; hi += 0.5; }
  let variance = 0;
  for (const v of values) variance += (v - mean) ** 2 / values.length;
  const counts = new Array(bins).fill(0);
  for (const v of values) counts[Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins))]++;
  const { ref } = useCanvas((g, w, h, c) => {
    const max = Math.max(1, ...counts), bw = w / bins;
    g.fillStyle = c.series[(color - 1) % 8];
    counts.forEach((n, i) => { const bh = (n / max) * (h - 18); g.fillRect(i * bw + 0.5, h - 14 - bh, Math.max(1, bw - 1), bh); });
    g.fillStyle = c.muted; g.font = '10px system-ui, sans-serif';
    g.textAlign = 'left'; g.fillText(fmt(lo, 2), 0, h - 2);
    g.textAlign = 'right'; g.fillText(fmt(hi, 2), w, h - 2);
  });
  return (
    <figure className="chart">
      <figcaption><strong>{title}</strong> <span className="muted">n={values.length} · mean {fmt(mean, 3)} · sd {fmt(Math.sqrt(variance), 3)}</span></figcaption>
      <canvas ref={ref} style={{ height }} role="img" aria-label={`${title} histogram`} />
    </figure>
  );
}
