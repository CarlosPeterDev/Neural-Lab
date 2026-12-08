import { RNG } from '../core/rng';
import type { Dataset } from './types';

export interface GenOptions { samples: number; noise: number; seed: number; classes?: number; }
export type GeneratorId = 'linear' | 'xor' | 'circles' | 'moons' | 'clusters' | 'spiral' | 'blobs3d' | 'sine' | 'poly' | 'step' | 'surface';

export const GENERATORS: Record<GeneratorId, { name: string; task: 'classification' | 'regression'; multi?: boolean }> = {
  linear: { name: 'Linear', task: 'classification' },
  xor: { name: 'XOR', task: 'classification' },
  circles: { name: 'Circles', task: 'classification' },
  moons: { name: 'Moons', task: 'classification' },
  clusters: { name: 'Clusters', task: 'classification', multi: true },
  spiral: { name: 'Spiral', task: 'classification' },
  blobs3d: { name: '3D clusters', task: 'classification', multi: true },
  sine: { name: 'Sine curve', task: 'regression' },
  poly: { name: 'Cubic curve', task: 'regression' },
  step: { name: 'Step curve', task: 'regression' },
  surface: { name: '3D surface', task: 'regression' },
};

export function generate(id: GeneratorId, o: GenOptions): Dataset {
  const rng = new RNG(o.seed);
  const n = Math.max(4, Math.min(5000, Math.floor(o.samples)));
  const noise = Math.max(0, o.noise);
  const g = GENERATORS[id];
  if (!g) throw new Error(`Unknown generator ${id}`);
  const x: number[][] = [], y: number[] = [];
  const k = g.multi ? Math.max(2, Math.min(8, o.classes ?? 3)) : 2;
  const jit = () => rng.normal() * noise;
  for (let i = 0; i < n; i++) {
    const c = i % k;
    switch (id) {
      case 'linear': {
        const a = rng.uniform(-1, 1), b = rng.uniform(-1, 1);
        x.push([a + jit() * 0.5, b + jit() * 0.5]); y.push(a + b > 0 ? 1 : 0); break;
      }
      case 'xor': {
        const a = rng.uniform(-1, 1), b = rng.uniform(-1, 1);
        x.push([a + jit() * 0.5, b + jit() * 0.5]); y.push(a * b < 0 ? 1 : 0); break;
      }
      case 'circles': {
        const t = rng.uniform(0, 2 * Math.PI), r = c === 0 ? 1 : 0.45;
        x.push([r * Math.cos(t) + jit() * 0.5, r * Math.sin(t) + jit() * 0.5]); y.push(c); break;
      }
      case 'moons': {
        const t = rng.uniform(0, Math.PI);
        const p = c === 0 ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 0.5 - Math.sin(t)];
        x.push([p[0] + jit() * 0.5, p[1] + jit() * 0.5]); y.push(c); break;
      }
      case 'clusters': {
        const th = (2 * Math.PI * c) / k;
        x.push([Math.cos(th) + rng.normal() * (0.1 + noise), Math.sin(th) + rng.normal() * (0.1 + noise)]); y.push(c); break;
      }
      case 'spiral': {
        const r = rng.uniform(0.05, 1), t = r * 3.5 * Math.PI + c * Math.PI;
        x.push([r * Math.cos(t) + jit() * 0.15, r * Math.sin(t) + jit() * 0.15]); y.push(c); break;
      }
      case 'blobs3d': {
        const th = (2 * Math.PI * c) / k;
        x.push([Math.cos(th), Math.sin(th), c % 2 ? 0.7 : -0.7].map(v => v + rng.normal() * (0.15 + noise))); y.push(c); break;
      }
      case 'sine': { const a = rng.uniform(-3.14, 3.14); x.push([a]); y.push(Math.sin(1.5 * a) + jit()); break; }
      case 'poly': { const a = rng.uniform(-2, 2); x.push([a]); y.push(0.5 * a ** 3 - a + jit()); break; }
      case 'step': { const a = rng.uniform(-3, 3); x.push([a]); y.push((a < -1 ? -1 : a < 1 ? 0.5 : -0.2) + jit()); break; }
      case 'surface': { const a = rng.uniform(-2, 2), b = rng.uniform(-2, 2); x.push([a, b]); y.push(Math.sin(a) * Math.cos(b) + jit()); break; }
    }
  }
  const dims = x[0].length;
  return {
    name: g.name, task: g.task, x, y,
    featureNames: Array.from({ length: dims }, (_, i) => `x${i + 1}`),
    targetName: g.task === 'classification' ? 'class' : 'y',
    classNames: g.task === 'classification' ? Array.from({ length: k }, (_, i) => `class ${i}`) : [],
  };
}
