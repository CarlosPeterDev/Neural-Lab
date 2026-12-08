export type Theme = 'system' | 'light' | 'dark';
export type Quality = 'auto' | 'low' | 'medium' | 'high';
export interface Settings { theme: Theme; quality: Quality; }
export interface QualityProfile { tier: 'low' | 'medium' | 'high'; boundaryRes: number; snapshotMs: number; maxNodes: number; maxEdges: number; dprCap: number; }

export const PROFILES: Record<QualityProfile['tier'], QualityProfile> = {
  low: { tier: 'low', boundaryRes: 32, snapshotMs: 300, maxNodes: 10, maxEdges: 250, dprCap: 1.5 },
  medium: { tier: 'medium', boundaryRes: 48, snapshotMs: 150, maxNodes: 18, maxEdges: 800, dprCap: 2 },
  high: { tier: 'high', boundaryRes: 72, snapshotMs: 90, maxNodes: 32, maxEdges: 2500, dprCap: 2.5 },
};

export function detectTier(): QualityProfile['tier'] {
  const nav = navigator as Navigator & { deviceMemory?: number };
  const cores = nav.hardwareConcurrency || 4, mem = nav.deviceMemory ?? 8;
  const small = Math.min(screen.width, screen.height) < 600;
  if (cores <= 4 || mem <= 3) return 'low';
  if (small || cores <= 6 || mem <= 4) return 'medium';
  return 'high';
}
export const profileFor = (q: Quality): QualityProfile => PROFILES[q === 'auto' ? detectTier() : q];

export function loadSettings(): Settings {
  try { return { theme: 'system', quality: 'auto', ...JSON.parse(localStorage.getItem('nnlab.settings') ?? '{}') }; }
  catch { return { theme: 'system', quality: 'auto' }; }
}
export function saveSettings(s: Settings) { try { localStorage.setItem('nnlab.settings', JSON.stringify(s)); } catch { /* storage blocked */ } }
export function applyTheme(t: Theme) {
  const dark = t === 'dark' || (t === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', dark ? '#0d1117' : '#f6f8fb');
}
