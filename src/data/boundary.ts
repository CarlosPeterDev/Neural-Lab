import { Network } from '../core/network';
import { applyScaler, invertScaler, type Scaler } from './prepare';
import type { Dataset } from './types';

export interface View { x0: number; x1: number; y0: number; y1: number; }
export type Boundary =
  | { kind: 'grid'; res: number; view: View; cls: number[]; conf: number[] }
  | { kind: 'curve'; view: View; xs: number[]; ys: number[] };

export function dataView(d: Dataset): View {
  const range = (v: number[]) => {
    let lo = Infinity, hi = -Infinity;
    for (const a of v) { lo = Math.min(lo, a); hi = Math.max(hi, a); }
    if (!Number.isFinite(lo)) { lo = -1; hi = 1; }
    const pad = (hi - lo || 1) * 0.08;
    return [lo - pad, hi + pad];
  };
  const [x0, x1] = range(d.x.map(r => r[0]));
  const [y0, y1] = range(d.featureNames.length > 1 ? d.x.map(r => r[1]) : d.y);
  return { x0, x1, y0, y1 };
}

/**
 * Evaluates the real network over the plane. Available for 2-feature classification
 * (decision regions) and 1-feature regression (fitted curve); otherwise null.
 */
export function computeBoundary(net: Network, d: Dataset, xs: Scaler, ys: Scaler, res: number): Boundary | null {
  const view = dataView(d);
  // bound the work: large networks get a coarser grid
  const params = net.layers.reduce((s, l) => s + l.W.length + l.b.length, 0);
  res = Math.max(12, Math.min(res, Math.floor(Math.sqrt(2e7 / params))));
  if (d.task === 'classification' && d.featureNames.length === 2) {
    const cls: number[] = [], conf: number[] = [];
    for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
      const raw = [view.x0 + ((i + 0.5) / res) * (view.x1 - view.x0), view.y1 - ((j + 0.5) / res) * (view.y1 - view.y0)];
      const p = net.forward(applyScaler(xs, raw));
      if (p.length === 1) { cls.push(p[0] >= 0.5 ? 1 : 0); conf.push(Math.min(1, Math.abs(p[0] - 0.5) * 2)); }
      else {
        let b = 0;
        for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k;
        cls.push(b); conf.push(Math.max(0, Math.min(1, (p[b] - 1 / p.length) / (1 - 1 / p.length))));
      }
    }
    return { kind: 'grid', res, view, cls, conf };
  }
  if (d.task === 'regression' && d.featureNames.length === 1) {
    const X: number[] = [], Y: number[] = [];
    for (let i = 0; i <= res * 2; i++) {
      const x = view.x0 + (i / (res * 2)) * (view.x1 - view.x0);
      X.push(x); Y.push(invertScaler(ys, net.forward(applyScaler(xs, [x])))[0]);
    }
    return { kind: 'curve', view, xs: X, ys: Y };
  }
  return null;
}
