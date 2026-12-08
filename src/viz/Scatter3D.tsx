import { useRef, useState } from 'react';
import { useCanvas } from './canvas';

/** Rotatable orthographic 3-D scatter; drag to rotate. */
export function Scatter3D({ points, colorIndex, labels }: { points: [number, number, number][]; colorIndex: number[]; labels: [string, string, string] }) {
  const [rot, setRot] = useState({ yaw: 0.7, pitch: 0.4 });
  const drag = useRef<{ x: number; y: number } | null>(null);
  const range = [0, 1, 2].map(k => {
    let lo = Infinity, hi = -Infinity;
    for (const p of points) { lo = Math.min(lo, p[k]); hi = Math.max(hi, p[k]); }
    return [lo, hi - lo || 1];
  });
  const { ref } = useCanvas((g, w, h, c) => {
    const s = Math.min(w, h) * 0.3;
    const cy = Math.cos(rot.yaw), sy = Math.sin(rot.yaw), cp = Math.cos(rot.pitch), sp = Math.sin(rot.pitch);
    const project = (x: number, y: number, z: number) => {
      const X = cy * x + sy * z, Z = -sy * x + cy * z;
      return { x: w / 2 + X * s, y: h / 2 - (cp * y - sp * Z) * s, depth: sp * y + cp * Z };
    };
    g.font = '11px system-ui, sans-serif';
    const o = project(-1, -1, -1);
    ([[1, -1, -1], [-1, 1, -1], [-1, -1, 1]] as const).forEach((e, i) => {
      const p = project(e[0], e[1], e[2]);
      g.strokeStyle = c.muted; g.beginPath(); g.moveTo(o.x, o.y); g.lineTo(p.x, p.y); g.stroke();
      g.fillStyle = c.muted; g.fillText(labels[i], p.x + 4, p.y);
    });
    points
      .map((p, i) => ({ ...project(...(p.map((v, k) => ((v - range[k][0]) / range[k][1]) * 2 - 1) as [number, number, number])), i }))
      .sort((a, b) => a.depth - b.depth)
      .forEach(p => {
        g.globalAlpha = 0.55 + 0.45 * Math.max(0, Math.min(1, (p.depth + 1.5) / 3));
        g.fillStyle = c.series[colorIndex[p.i] % 8];
        g.beginPath(); g.arc(p.x, p.y, 3.2, 0, 7); g.fill();
      });
    g.globalAlpha = 1;
  });
  return (
    <canvas
      ref={ref} className="plot2d grab" role="img" aria-label="3D scatter plot, drag to rotate"
      onPointerDown={e => { drag.current = { x: e.clientX, y: e.clientY }; e.currentTarget.setPointerCapture(e.pointerId); }}
      onPointerMove={e => {
        if (!drag.current) return;
        const dx = e.clientX - drag.current.x, dy = e.clientY - drag.current.y;
        drag.current = { x: e.clientX, y: e.clientY };
        setRot(r => ({ yaw: r.yaw + dx * 0.01, pitch: Math.max(-1.4, Math.min(1.4, r.pitch + dy * 0.01)) }));
      }}
      onPointerUp={() => { drag.current = null; }}
      onPointerCancel={() => { drag.current = null; }}
    />
  );
}
