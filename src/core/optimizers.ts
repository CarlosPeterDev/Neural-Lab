import type { OptimizerName } from './types';

export interface OptimHyper { momentum: number; beta1: number; beta2: number; }

/** Stateful optimiser over a fixed list of parameter arrays. */
export class Optimizer {
  private m: Float64Array[];
  private v: Float64Array[];
  private t = 0;
  constructor(readonly name: OptimizerName, sizes: number[], readonly hp: OptimHyper = { momentum: 0.9, beta1: 0.9, beta2: 0.999 }) {
    this.m = sizes.map(n => new Float64Array(n));
    this.v = sizes.map(n => new Float64Array(n));
  }

  step(params: Float64Array[], grads: Float64Array[], lr: number): void {
    this.t++;
    const { momentum, beta1, beta2 } = this.hp;
    const eps = 1e-8;
    const c1 = 1 - Math.pow(beta1, this.t), c2 = 1 - Math.pow(beta2, this.t);
    for (let p = 0; p < params.length; p++) {
      const w = params[p], g = grads[p], m = this.m[p], v = this.v[p];
      for (let i = 0; i < w.length; i++) {
        switch (this.name) {
          case 'sgd': w[i] -= lr * g[i]; break;
          case 'momentum': m[i] = momentum * m[i] + g[i]; w[i] -= lr * m[i]; break;
          case 'rmsprop': v[i] = beta1 * v[i] + (1 - beta1) * g[i] * g[i]; w[i] -= (lr * g[i]) / (Math.sqrt(v[i]) + eps); break;
          case 'adam':
            m[i] = beta1 * m[i] + (1 - beta1) * g[i];
            v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i];
            w[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
            break;
        }
      }
    }
  }
}
