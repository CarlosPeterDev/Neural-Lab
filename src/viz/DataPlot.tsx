import type { Boundary, View } from '../data/boundary';
import { dataView } from '../data/boundary';
import type { Dataset } from '../data/types';
import { useCanvas } from './canvas';

interface Props { dataset: Dataset; boundary?: Boundary | null; heldOut?: Set<number>; featureX?: number; featureY?: number; onAdd?: (x: number, y: number) => void; height?: number; highlight?: number; }

/** 2-D scatter of the data over the network's real predictions. */
export function DataPlot({ dataset: d, boundary, heldOut, featureX = 0, featureY = 1, onAdd, height, highlight }: Props) {
  const one = d.featureNames.length === 1;
  const fx = Math.min(featureX, d.featureNames.length - 1), fy = Math.min(featureY, d.featureNames.length - 1);
  const view: View = boundary ? boundary.view : dataView(one ? d : { ...d, featureNames: [d.featureNames[fx], d.featureNames[fy]], x: d.x.map(r => [r[fx], r[fy]]) });
  const { ref, size } = useCanvas((g, w, h, c) => {
    const px = (x: number) => ((x - view.x0) / (view.x1 - view.x0)) * w;
    const py = (y: number) => (1 - (y - view.y0) / (view.y1 - view.y0)) * h;
    if (boundary?.kind === 'grid') {
      // paint one pixel per cell off-screen, then scale: no seams between cells
      const { res } = boundary;
      const off = document.createElement('canvas');
      off.width = off.height = res;
      const og = off.getContext('2d')!;
      for (let k = 0; k < res * res; k++) {
        og.globalAlpha = 0.07 + 0.38 * boundary.conf[k];
        og.fillStyle = c.series[boundary.cls[k] % 8];
        og.fillRect(k % res, Math.floor(k / res), 1, 1);
      }
      g.imageSmoothingEnabled = true;
      g.drawImage(off, 0, 0, w, h);
      g.globalAlpha = 1;
    }
    g.strokeStyle = c.grid; g.lineWidth = 1;
    if (view.x0 < 0 && view.x1 > 0) { g.beginPath(); g.moveTo(px(0), 0); g.lineTo(px(0), h); g.stroke(); }
    if (view.y0 < 0 && view.y1 > 0) { g.beginPath(); g.moveTo(0, py(0)); g.lineTo(w, py(0)); g.stroke(); }
    const r = d.x.length > 1000 ? 2 : 3.4;
    const [ylo, yhi] = d.task === 'regression' && !one ? [Math.min(...d.y), Math.max(...d.y)] : [0, 1];
    d.x.forEach((row, i) => {
      const x = px(row[fx]), y = py(one ? d.y[i] : row[fy]);
      g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2);
      if (d.task === 'classification') g.fillStyle = c.series[d.y[i] % 8];
      else if (one) g.fillStyle = c.series[0];
      else { const t = (d.y[i] - ylo) / (yhi - ylo || 1); g.fillStyle = `hsl(${220 - 200 * t} 80% 55%)`; }
      if (heldOut?.has(i)) { g.lineWidth = 1.6; g.strokeStyle = g.fillStyle as string; g.stroke(); }
      else { g.fill(); g.lineWidth = 0.8; g.strokeStyle = c.panel; g.stroke(); }
      if (i === highlight) { g.lineWidth = 2.5; g.strokeStyle = c.text; g.beginPath(); g.arc(x, y, r + 4, 0, 7); g.stroke(); }
    });
    if (boundary?.kind === 'curve') {
      g.strokeStyle = c.series[1]; g.lineWidth = 2.5; g.beginPath();
      boundary.xs.forEach((x, i) => (i ? g.lineTo(px(x), py(boundary.ys[i])) : g.moveTo(px(x), py(boundary.ys[i]))));
      g.stroke();
    }
    g.fillStyle = c.muted; g.font = '11px system-ui, sans-serif';
    g.textAlign = 'right'; g.fillText(d.featureNames[fx], w - 5, h - 6);
    g.textAlign = 'left'; g.fillText(one ? d.targetName : d.featureNames[fy], 5, 13);
  });
  return (
    <canvas
      ref={ref} className={`plot2d${onAdd ? ' crosshair' : ''}`} style={height ? { height, aspectRatio: 'auto' } : undefined}
      role="img" aria-label="Data and model predictions"
      onClick={e => {
        if (!onAdd) return;
        const r = e.currentTarget.getBoundingClientRect();
        onAdd(view.x0 + ((e.clientX - r.left) / size.w) * (view.x1 - view.x0), view.y1 - ((e.clientY - r.top) / size.h) * (view.y1 - view.y0));
      }}
    />
  );
}
