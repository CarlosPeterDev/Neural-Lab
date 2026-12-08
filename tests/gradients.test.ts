import { describe, expect, it } from 'vitest';
import { Network } from '../src/core/network';
import { RNG } from '../src/core/rng';
import { traceSample } from '../src/core/trace';
import type { Activation, LossName } from '../src/core/types';

const H = 1e-6;
const close = (analytic: number, numeric: number) => {
  const scale = Math.max(1e-3, Math.abs(analytic) + Math.abs(numeric));
  expect(Math.abs(analytic - numeric) / scale).toBeLessThan(1e-4);
};

function check(hidden: Activation, out: Activation, units: number, loss: LossName) {
  const net = new Network({ inputSize: 3, init: 'xavier', layers: [{ units: 5, activation: hidden }, { units: 4, activation: hidden }, { units, activation: out }] }, 5);
  const rng = new RNG(9);
  for (const L of net.layers) for (let i = 0; i < L.b.length; i++) L.b[i] = rng.uniform(-0.3, 0.3);
  const x = [0.4, -0.7, 1.1];
  const y = loss === 'cce' ? [0, 1, 0].slice(0, units) : loss === 'bce' ? [1] : Array.from({ length: units }, (_, i) => 0.2 * i);
  net.forward(x); net.zeroGrad(); net.backward(x, y, loss);
  const grads = net.layers.map(L => ({ w: L.gW.slice(), b: L.gb.slice() }));
  net.layers.forEach((L, l) => {
    for (const [arr, g] of [[L.W, grads[l].w], [L.b, grads[l].b]] as const) {
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        arr[i] = v + H; const hi = net.loss(x, y, loss);
        arr[i] = v - H; const lo = net.loss(x, y, loss);
        arr[i] = v;
        close(g[i], (hi - lo) / (2 * H));
      }
    }
  });
}

describe('dense backpropagation matches finite differences', () => {
  for (const a of ['relu', 'leaky_relu', 'sigmoid', 'tanh', 'linear', 'softmax'] as Activation[]) {
    it(`hidden ${a} with MSE`, () => check(a, 'linear', 3, 'mse'));
  }
  it('sigmoid + BCE', () => check('tanh', 'sigmoid', 1, 'bce'));
  it('softmax + CCE', () => check('tanh', 'softmax', 3, 'cce'));
  it('softmax output + MSE (full Jacobian)', () => check('tanh', 'softmax', 3, 'mse'));
  it('linear output + BCE is not silently accepted by trace', () => {
    const s = new Network({ inputSize: 1, init: 'auto', layers: [{ units: 1, activation: 'linear' }] }).toState();
    expect(() => traceSample(s, [1], [1], 'bce')).toThrow(/Sigmoid/);
  });

  it('forward pass matches a hand computation', () => {
    const net = Network.fromState({
      spec: { inputSize: 2, init: 'zeros', layers: [{ units: 2, activation: 'relu' }, { units: 1, activation: 'sigmoid' }] },
      weights: [[1, -1, 0.5, 0.5], [2, -1]], biases: [[0, -1], [0.5]], masks: [[1, 1, 1, 1], [1, 1]],
    });
    // h = relu([3-1, 0.5*3+0.5*1-1]) = [2, 1]; out = sigmoid(2*2 - 1 + 0.5)
    expect(net.forward([3, 1])[0]).toBeCloseTo(1 / (1 + Math.exp(-3.5)), 12);
  });

  it('dropout gradients match finite differences for a fixed mask', () => {
    const net = new Network({ inputSize: 2, init: 'xavier', layers: [{ units: 6, activation: 'tanh' }, { units: 1, activation: 'linear' }] }, 3);
    const x = [0.5, -0.2], y = [0.7];
    const run = () => { const p = net.forward(x, 0.5, new RNG(4))[0]; return (p - y[0]) ** 2; };
    run(); net.zeroGrad(); net.backward(x, y, 'mse');
    const g = net.layers[0].gW.slice();
    for (let i = 0; i < g.length; i++) {
      const v = net.layers[0].W[i];
      net.layers[0].W[i] = v + H; const hi = run();
      net.layers[0].W[i] = v - H; const lo = run();
      net.layers[0].W[i] = v;
      close(g[i], (hi - lo) / (2 * H));
    }
  });
});
