import type { Activation, LossName } from './types';

const EPS = 1e-12;
const clamp = (p: number) => Math.min(1 - EPS, Math.max(EPS, p));

/** Loss for one sample. MSE and BCE average over output units; CCE sums over classes. */
export function sampleLoss(loss: LossName, p: ArrayLike<number>, y: ArrayLike<number>): number {
  let s = 0;
  const n = p.length;
  if (loss === 'mse') {
    for (let i = 0; i < n; i++) s += (p[i] - y[i]) ** 2;
    return s / n;
  }
  if (loss === 'bce') {
    for (let i = 0; i < n; i++) { const q = clamp(p[i]); s -= y[i] * Math.log(q) + (1 - y[i]) * Math.log(1 - q); }
    return s / n;
  }
  for (let i = 0; i < n; i++) if (y[i] !== 0) s -= y[i] * Math.log(clamp(p[i]));
  return s;
}

/** dLoss/dOutput. */
export function lossGrad(loss: LossName, p: Float64Array, y: ArrayLike<number>, out: Float64Array): void {
  const n = p.length;
  for (let i = 0; i < n; i++) {
    if (loss === 'mse') out[i] = (2 * (p[i] - y[i])) / n;
    else if (loss === 'bce') { const q = clamp(p[i]); out[i] = (q - y[i]) / (q * (1 - q)) / n; }
    else out[i] = -y[i] / clamp(p[i]);
  }
}

/**
 * For the pairs sigmoid+BCE and softmax+CCE the gradient w.r.t. z simplifies to (a - y),
 * which stays numerically stable when the output saturates. Returns true if applied.
 */
export function fusedOutputDelta(loss: LossName, act: Activation, a: Float64Array, y: ArrayLike<number>, delta: Float64Array): boolean {
  const n = a.length;
  if (loss === 'bce' && act === 'sigmoid') { for (let i = 0; i < n; i++) delta[i] = (a[i] - y[i]) / n; return true; }
  if (loss === 'cce' && act === 'softmax') { for (let i = 0; i < n; i++) delta[i] = a[i] - y[i]; return true; }
  return false;
}

export function validateLossPairing(loss: LossName, act: Activation, units: number): string | null {
  if (loss === 'bce' && act !== 'sigmoid') return 'Binary Cross Entropy needs a Sigmoid output layer.';
  if (loss === 'cce' && act !== 'softmax') return 'Categorical Cross Entropy needs a Softmax output layer.';
  if (loss === 'cce' && units < 2) return 'Categorical Cross Entropy needs at least 2 output units.';
  if (act === 'softmax' && units < 2) return 'Softmax needs at least 2 units (one unit would always output 1).';
  return null;
}
