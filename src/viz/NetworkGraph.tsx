import { useEffect, useMemo, useRef, useState } from 'react';
import type { NetworkState } from '../core/types';
import { profileFor } from '../state/settings';
import { useApp } from '../state/store';
import { useCanvas } from './canvas';

export type Selection =
  | { kind: 'node'; layer: number; index: number } // layer 0 = inputs
  | { kind: 'edge'; layer: number; from: number; to: number } // layer = parameter layer (0-based)
  | null;

interface Props { network: NetworkState; selection: Selection; onSelect: (s: Selection) => void; activations?: number[][]; inputNames?: string[]; height?: number; }

const DX = 150, DY = 44, R = 14;

export function NetworkGraph({ network, selection, onSelect, activations, inputNames, height }: Props) {
  const { settings } = useApp();
  const q = profileFor(settings.quality);
  const sizes = useMemo(() => [network.spec.inputSize, ...network.spec.layers.map(l => l.units)], [network.spec]);
  const shown = sizes.map(n => Math.min(n, q.maxNodes));
  const tallest = Math.max(...shown);
  const pos = (l: number, i: number) => ({ x: l * DX, y: (i - (shown[l] - 1) / 2) * DY });
  const world = { w: (sizes.length - 1) * DX + 90, h: (tallest - 1) * DY + 90 };
  // view = zoom and pan relative to the fitted layout
  const [view, setView] = useState({ k: 1, x: 0, y: 0 });
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const gesture = useRef({ moved: 0 });

  const transform = (w: number, h: number) => {
    const fit = Math.min(w / world.w, h / world.h, 1.4);
    const k = fit * view.k;
    return { k, ox: w / 2 + view.x - ((sizes.length - 1) * DX * k) / 2, oy: h / 2 + view.y };
  };

  const edges = useMemo(() => {
    const out: { l: number; i: number; o: number; w: number }[] = [];
    for (let l = 0; l < network.spec.layers.length; l++) {
      const nIn = sizes[l];
      for (let o = 0; o < shown[l + 1]; o++) for (let i = 0; i < shown[l]; i++) {
        const k = o * nIn + i;
        if (network.masks[l][k]) out.push({ l, i, o, w: network.weights[l][k] });
      }
    }
    if (out.length > q.maxEdges) { out.sort((a, b) => Math.abs(b.w) - Math.abs(a.w)); out.length = q.maxEdges; }
    return out;
  }, [network, q.maxEdges, q.maxNodes]);

  const { ref, size } = useCanvas((g, w, h, c) => {
    const t = transform(w, h);
    g.save(); g.translate(t.ox, t.oy); g.scale(t.k, t.k);
    let max = 1e-9;
    for (const e of edges) max = Math.max(max, Math.abs(e.w));
    for (const e of edges) {
      const a = pos(e.l, e.i), b = pos(e.l + 1, e.o), m = Math.abs(e.w) / max;
      const sel = selection?.kind === 'edge' && selection.layer === e.l && selection.from === e.i && selection.to === e.o;
      const touches = selection?.kind === 'node' && ((selection.layer === e.l && selection.index === e.i) || (selection.layer === e.l + 1 && selection.index === e.o));
      g.globalAlpha = sel || touches ? 1 : selection ? 0.12 : 0.18 + 0.72 * m;
      g.strokeStyle = e.w >= 0 ? c.pos : c.neg;
      g.lineWidth = (sel ? 3 : 0.5) + 4 * m;
      g.beginPath(); g.moveTo(a.x + R, a.y); g.lineTo(b.x - R, b.y); g.stroke();
    }
    g.globalAlpha = 1;
    sizes.forEach((n, l) => {
      let amax = 1e-9;
      const acts = activations?.[l];
      if (acts) for (const v of acts) amax = Math.max(amax, Math.abs(v));
      for (let i = 0; i < shown[l]; i++) {
        const p = pos(l, i);
        g.beginPath(); g.arc(p.x, p.y, R, 0, Math.PI * 2);
        g.fillStyle = c.panel; g.fill();
        const v = acts ? acts[i] : l > 0 ? network.biases[l - 1][i] : 0;
        const scale = acts ? amax : Math.max(1, Math.abs(v));
        if (v) { g.globalAlpha = Math.min(0.85, Math.abs(v) / scale); g.fillStyle = v > 0 ? c.pos : c.neg; g.fill(); g.globalAlpha = 1; }
        const sel = selection?.kind === 'node' && selection.layer === l && selection.index === i;
        g.lineWidth = sel ? 3.5 : 1.5; g.strokeStyle = sel ? c.accent : c.muted; g.stroke();
        if (l === 0 && inputNames) { g.fillStyle = c.muted; g.font = '11px system-ui, sans-serif'; g.textAlign = 'right'; g.fillText(inputNames[i]?.slice(0, 10) ?? '', p.x - R - 4, p.y + 4); }
        if (acts) { g.fillStyle = c.text; g.font = '9px system-ui, sans-serif'; g.textAlign = 'center'; g.fillText(acts[i].toFixed(2), p.x, p.y + 3); }
      }
      const top = pos(l, 0).y - R - 10;
      g.fillStyle = c.muted; g.font = '12px system-ui, sans-serif'; g.textAlign = 'center';
      g.fillText(`${l === 0 ? 'input' : l === sizes.length - 1 ? 'output' : `hidden ${l}`} · ${n}`, l * DX, top);
      if (n > shown[l]) g.fillText(`+${n - shown[l]} not drawn`, l * DX, pos(l, shown[l] - 1).y + R + 14);
    });
    g.restore();
  });

  const zoomAt = (factor: number, cx: number, cy: number) => setView(v => {
    const k = Math.max(0.4, Math.min(6, v.k * factor)), f = k / v.k;
    return { k, x: cx - (cx - v.x) * f, y: cy - (cy - v.y) * f };
  });

  const pick = (sx: number, sy: number) => {
    const t = transform(size.w, size.h);
    const x = (sx - t.ox) / t.k, y = (sy - t.oy) / t.k, slack = 12 / t.k;
    for (let l = 0; l < sizes.length; l++) for (let i = 0; i < shown[l]; i++) {
      const p = pos(l, i);
      if (Math.hypot(p.x - x, p.y - y) <= R + slack / 2) return onSelect({ kind: 'node', layer: l, index: i });
    }
    let best: Selection = null, dist = slack;
    for (const e of edges) {
      const a = pos(e.l, e.i), b = pos(e.l + 1, e.o), ax = a.x + R, bx = b.x - R;
      const vx = bx - ax, vy = b.y - a.y;
      const u = Math.max(0, Math.min(1, ((x - ax) * vx + (y - a.y) * vy) / (vx * vx + vy * vy)));
      const d = Math.hypot(ax + u * vx - x, a.y + u * vy - y);
      if (d < dist) { dist = d; best = { kind: 'edge', layer: e.l, from: e.i, to: e.o }; }
    }
    onSelect(best);
  };

  const local = (e: { clientX: number; clientY: number; currentTarget: Element }) => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  // React's wheel listener is passive, so attach natively to stop the page scrolling while zooming
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2);
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [ref]);

  return (
    <div className="graph" style={height ? { height } : undefined}>
      <canvas
        ref={ref} role="img" aria-label="Network diagram. Tap a neuron or connection to inspect it."
        onPointerDown={e => {
          e.currentTarget.setPointerCapture(e.pointerId);
          if (!pointers.current.size) gesture.current.moved = 0;
          pointers.current.set(e.pointerId, local(e));
        }}
        onPointerMove={e => {
          const prev = pointers.current.get(e.pointerId);
          if (!prev) return;
          const now = local(e);
          const others = [...pointers.current.entries()].filter(([id]) => id !== e.pointerId);
          pointers.current.set(e.pointerId, now);
          gesture.current.moved += Math.hypot(now.x - prev.x, now.y - prev.y);
          if (others.length) {
            const o = others[0][1];
            const before = Math.hypot(prev.x - o.x, prev.y - o.y), after = Math.hypot(now.x - o.x, now.y - o.y);
            if (before > 0) zoomAt(after / before, (now.x + o.x) / 2 - size.w / 2, (now.y + o.y) / 2 - size.h / 2);
            gesture.current.moved += 100;
          } else setView(v => ({ ...v, x: v.x + now.x - prev.x, y: v.y + now.y - prev.y }));
        }}
        onPointerUp={e => {
          const had = pointers.current.delete(e.pointerId);
          if (had && !pointers.current.size && gesture.current.moved < 8) { const p = local(e); pick(p.x, p.y); }
        }}
        onPointerCancel={e => { pointers.current.delete(e.pointerId); }}
      />
      <div className="zoom">
        <button aria-label="Zoom in" onClick={() => zoomAt(1.25, 0, 0)}>＋</button>
        <button aria-label="Zoom out" onClick={() => zoomAt(0.8, 0, 0)}>－</button>
        <button aria-label="Reset view" onClick={() => setView({ k: 1, x: 0, y: 0 })}>Fit</button>
      </div>
    </div>
  );
}
