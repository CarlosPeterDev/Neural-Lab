import { describe, expect, it } from 'vitest';
import { Optimizer } from '../src/core/optimizers';
import type { OptimizerName } from '../src/core/types';

const one = (name: OptimizerName, steps: number, lr = 0.1) => {
  const o = new Optimizer(name, [1]);
  const w = [new Float64Array([1])];
  for (let i = 0; i < steps; i++) o.step(w, [new Float64Array([0.5])], lr);
  return w[0][0];
};

describe('optimizer update rules', () => {
  it('SGD', () => expect(one('sgd', 2)).toBeCloseTo(1 - 0.05 - 0.05, 12));
  it('Momentum accumulates velocity', () => expect(one('momentum', 2)).toBeCloseTo(1 - 0.05 - 0.1 * (0.9 * 0.5 + 0.5), 12));
  it('RMSProp first step', () => expect(one('rmsprop', 1)).toBeCloseTo(1 - (0.1 * 0.5) / (Math.sqrt(0.1 * 0.25) + 1e-8), 9));
  it('Adam first step has magnitude lr', () => expect(one('adam', 1)).toBeCloseTo(0.9, 6));
  for (const name of ['sgd', 'momentum', 'rmsprop', 'adam'] as OptimizerName[]) {
    it(`${name} minimises a quadratic`, () => {
      const o = new Optimizer(name, [2]);
      const w = [new Float64Array([4, -3])];
      for (let i = 0; i < 600; i++) o.step(w, [Float64Array.from(w[0], v => 2 * v)], 0.02);
      expect(Math.hypot(w[0][0], w[0][1])).toBeLessThan(0.1);
    });
  }
});
