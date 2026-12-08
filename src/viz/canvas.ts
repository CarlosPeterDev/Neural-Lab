import { useEffect, useRef, useState } from 'react';
import { getState, useApp } from '../state/store';
import { profileFor } from '../state/settings';

export interface Colors { bg: string; panel: string; text: string; muted: string; grid: string; accent: string; pos: string; neg: string; series: string[]; }
export function colors(): Colors {
  const s = getComputedStyle(document.documentElement);
  const v = (n: string) => s.getPropertyValue(n).trim();
  return { bg: v('--bg'), panel: v('--panel'), text: v('--text'), muted: v('--muted'), grid: v('--line'), accent: v('--accent'), pos: v('--pos'), neg: v('--neg'), series: [1, 2, 3, 4, 5, 6, 7, 8].map(i => v(`--s${i}`)) };
}

/** Sizes a canvas to its container (device-pixel aware) and redraws on every render. */
export function useCanvas(draw: (g: CanvasRenderingContext2D, w: number, h: number, c: Colors) => void) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const { settings } = useApp();
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const el = ref.current;
    if (!el || !size.w || !size.h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, profileFor(getState().settings.quality).dprCap);
    const W = Math.round(size.w * dpr), H = Math.round(size.h * dpr);
    if (el.width !== W || el.height !== H) { el.width = W; el.height = H; }
    const g = el.getContext('2d');
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size.w, size.h);
    draw(g, size.w, size.h, colors());
  });
  void settings;
  return { ref, size };
}

export const fmt = (v: number | null | undefined, digits = 4): string => {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) return v.toExponential(2);
  return String(Number(v.toFixed(digits)));
};
export const pct = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(1)}%`);
