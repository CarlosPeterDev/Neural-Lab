import type { Activation } from './types';

export const LEAKY_SLOPE = 0.01;

/** Applies the activation to z[off..off+n) writing into a. */
export function activate(kind: Activation, z: Float64Array, a: Float64Array): void {
  const n = z.length;
  switch (kind) {
    case 'relu': for (let i = 0; i < n; i++) a[i] = z[i] > 0 ? z[i] : 0; break;
    case 'leaky_relu': for (let i = 0; i < n; i++) a[i] = z[i] > 0 ? z[i] : LEAKY_SLOPE * z[i]; break;
    case 'sigmoid': for (let i = 0; i < n; i++) a[i] = sigmoid(z[i]); break;
    case 'tanh': for (let i = 0; i < n; i++) a[i] = Math.tanh(z[i]); break;
    case 'linear': a.set(z); break;
    case 'softmax': {
      let m = -Infinity;
      for (let i = 0; i < n; i++) if (z[i] > m) m = z[i];
      let s = 0;
      for (let i = 0; i < n; i++) { a[i] = Math.exp(z[i] - m); s += a[i]; }
      for (let i = 0; i < n; i++) a[i] /= s;
      break;
    }
  }
}

export function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

/** delta = (da/dz)^T · dA. Softmax uses its full Jacobian. */
export function backActivate(kind: Activation, z: Float64Array, a: Float64Array, dA: Float64Array, delta: Float64Array): void {
  const n = z.length;
  switch (kind) {
    case 'relu': for (let i = 0; i < n; i++) delta[i] = z[i] > 0 ? dA[i] : 0; break;
    case 'leaky_relu': for (let i = 0; i < n; i++) delta[i] = z[i] > 0 ? dA[i] : LEAKY_SLOPE * dA[i]; break;
    case 'sigmoid': for (let i = 0; i < n; i++) delta[i] = dA[i] * a[i] * (1 - a[i]); break;
    case 'tanh': for (let i = 0; i < n; i++) delta[i] = dA[i] * (1 - a[i] * a[i]); break;
    case 'linear': delta.set(dA); break;
    case 'softmax': {
      let dot = 0;
      for (let i = 0; i < n; i++) dot += a[i] * dA[i];
      for (let i = 0; i < n; i++) delta[i] = a[i] * (dA[i] - dot);
      break;
    }
  }
}
