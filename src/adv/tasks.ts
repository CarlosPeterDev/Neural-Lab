import { RNG } from '../core/rng';

export type TaskId = 'shapes' | 'recall' | 'sine' | 'reverse' | 'copy';
export interface Sample { input: Float64Array; target: number[]; }

export const SHAPE_NAMES = ['horizontal', 'vertical', 'diagonal', 'box'];

export const TASKS: Record<TaskId, { name: string; description: string; kind: 'class' | 'regression' | 'tokens' }> = {
  shapes: { name: 'Shape images', kind: 'class', description: 'Classify noisy 8×8 images: horizontal bar, vertical bar, diagonal or hollow box, at random positions.' },
  recall: { name: 'Remember first symbol', kind: 'class', description: 'The first step holds a +1 or −1 signal; the rest is noise. Predict that sign at the end. Chance = 50%.' },
  sine: { name: 'Sine forecasting', kind: 'regression', description: 'Predict the next value of a sine wave with random frequency and phase.' },
  reverse: { name: 'Reverse a sequence', kind: 'tokens', description: 'Output the input digits in reverse order.' },
  copy: { name: 'Copy a sequence', kind: 'tokens', description: 'Output the input digits unchanged.' },
};

export const IMG = 8;

function shapeImage(label: number, rng: RNG, noise: number): Float64Array {
  const img = new Float64Array(IMG * IMG);
  const set = (y: number, x: number) => { img[y * IMG + x] = 1; };
  const len = 5, a = rng.int(IMG - len + 1), b = rng.int(IMG);
  if (label === 0) for (let i = 0; i < len; i++) set(b, a + i);
  else if (label === 1) for (let i = 0; i < len; i++) set(a + i, b);
  else if (label === 2) { const c = rng.int(IMG - len + 1), flip = rng.next() < 0.5; for (let i = 0; i < len; i++) set(a + i, flip ? c + len - 1 - i : c + i); }
  else { const s = 4, y = rng.int(IMG - s + 1), x = rng.int(IMG - s + 1); for (let i = 0; i < s; i++) { set(y, x + i); set(y + s - 1, x + i); set(y + i, x); set(y + i, x + s - 1); } }
  for (let i = 0; i < img.length; i++) img[i] += rng.normal() * noise;
  return img;
}

export function makeSample(task: TaskId, rng: RNG, opts: { seqLen: number; vocab: number; noise: number }): Sample {
  const { seqLen: T, vocab, noise } = opts;
  if (task === 'shapes') { const label = rng.int(4); return { input: shapeImage(label, rng, noise), target: [label] }; }
  if (task === 'recall') {
    const label = rng.int(2), x = new Float64Array(T);
    for (let t = 1; t < T; t++) x[t] = rng.normal() * noise;
    x[0] = label ? 1 : -1;
    return { input: x, target: [label] };
  }
  if (task === 'sine') {
    const f = rng.uniform(0.3, 0.9), ph = rng.uniform(0, 6.28), x = new Float64Array(T);
    for (let t = 0; t < T; t++) x[t] = Math.sin(f * t + ph) + rng.normal() * noise * 0.2;
    return { input: x, target: [Math.sin(f * T + ph)] };
  }
  const x = new Float64Array(T);
  for (let t = 0; t < T; t++) x[t] = rng.int(vocab);
  const y = Array.from(x);
  return { input: x, target: task === 'reverse' ? y.reverse() : y };
}
