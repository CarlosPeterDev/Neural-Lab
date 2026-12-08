import { useState } from 'react';
import { fmt, useCanvas } from './canvas';

export interface Series { name: string; points: [number, number][]; color?: number; dashed?: boolean; }

export function LineChart({ title, series, log = false, height = 190, xLabel = 'epoch' }: { title: string; series: Series[]; log?: boolean; height?: number; xLabel?: string }) {
  const [hover, setHover] = useState<number | null>(null);
  const all = series.flatMap(s => s.points);
  const usable = all.filter(p => Number.isFinite(p[1]) && (!log || p[1] > 0));
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of usable) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); const v = log ? Math.log10(y) : y; y0 = Math.min(y0, v); y1 = Math.max(y1, v); }
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) { y1 += Math.abs(y1) * 0.1 || 1; y0 -= Math.abs(y0) * 0.1 || 1; }
  const L = 46, R = 8, T = 8, B = 22;
  const { ref, size } = useCanvas((g, w, h, c) => {
    g.font = '11px system-ui, sans-serif';
    if (!usable.length) { g.fillStyle = c.muted; g.textAlign = 'center'; g.fillText('No data yet. Train to see this chart.', w / 2, h / 2); return; }
    const px = (x: number) => L + ((x - x0) / (x1 - x0)) * (w - L - R);
    const py = (v: number) => T + (1 - (v - y0) / (y1 - y0)) * (h - T - B);
    g.strokeStyle = c.grid; g.fillStyle = c.muted; g.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const v = y0 + ((y1 - y0) * i) / 4;
      g.beginPath(); g.moveTo(L, py(v)); g.lineTo(w - R, py(v)); g.stroke();
      g.textAlign = 'right'; g.fillText(fmt(log ? 10 ** v : v, 3), L - 5, py(v) + 4);
    }
    g.textAlign = 'left'; g.fillText(String(Math.round(x0)), L, h - 6);
    g.textAlign = 'right'; g.fillText(`${Math.round(x1)} ${xLabel}`, w - R, h - 6);
    series.forEach((s, i) => {
      g.strokeStyle = c.series[(s.color ?? i) % c.series.length]; g.lineWidth = 1.8; g.setLineDash(s.dashed ? [5, 4] : []);
      // draw at most ~2 points per pixel
      const stride = Math.max(1, Math.floor(s.points.length / (w * 2)));
      g.beginPath();
      let started = false;
      for (let k = 0; k < s.points.length; k += stride) {
        const [x, y] = s.points[Math.min(k + stride >= s.points.length ? s.points.length - 1 : k, s.points.length - 1)];
        if (!Number.isFinite(y) || (log && y <= 0)) continue;
        const X = px(x), Y = py(log ? Math.log10(y) : y);
        if (started) g.lineTo(X, Y); else g.moveTo(X, Y);
        started = true;
      }
      g.stroke();
      if (s.points.length === 1) { g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(px(s.points[0][0]), py(log ? Math.log10(s.points[0][1]) : s.points[0][1]), 3, 0, 7); g.fill(); }
    });
    g.setLineDash([]);
    if (hover !== null) { g.strokeStyle = c.muted; g.lineWidth = 1; g.beginPath(); g.moveTo(px(hover), T); g.lineTo(px(hover), h - B); g.stroke(); }
  });
  const nearest = (s: Series) => {
    if (hover === null || !s.points.length) return s.points[s.points.length - 1];
    return s.points.reduce((a, b) => (Math.abs(b[0] - hover) < Math.abs(a[0] - hover) ? b : a));
  };
  return (
    <figure className="chart">
      <figcaption>
        <strong>{title}</strong>{log && <span className="muted"> · log scale</span>}
        {hover !== null && <span className="muted"> · {xLabel} {Math.round(hover)}</span>}
        <span className="legend">
          {series.map((s, i) => (
            <span key={s.name + i}><i style={{ background: `var(--s${((s.color ?? i) % 8) + 1})` }} />{s.name} <b>{fmt(nearest(s)?.[1])}</b></span>
          ))}
        </span>
      </figcaption>
      <canvas
        ref={ref} style={{ height }} role="img" aria-label={`${title} chart`}
        onPointerMove={e => {
          if (!usable.length) return;
          const r = e.currentTarget.getBoundingClientRect();
          const t = (e.clientX - r.left - L) / (size.w - L - R);
          setHover(x0 + Math.max(0, Math.min(1, t)) * (x1 - x0));
        }}
        onPointerLeave={() => setHover(null)}
      />
    </figure>
  );
}
