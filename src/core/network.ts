import { activate, backActivate } from './activations';
import { fusedOutputDelta, lossGrad, sampleLoss } from './losses';
import { RNG } from './rng';
import { ACTIVATIONS, LIMITS, type InitName, type LossName, type NetworkSpec, type NetworkState, type Activation } from './types';

export interface Layer {
  nIn: number; nOut: number; activation: Activation;
  W: Float64Array; b: Float64Array; mask: Float64Array;
  gW: Float64Array; gb: Float64Array;
  // per-sample scratch buffers
  z: Float64Array; a: Float64Array; delta: Float64Array; dA: Float64Array;
  keep: Float64Array;
}

export function countParams(spec: NetworkSpec): number {
  let prev = spec.inputSize, n = 0;
  for (const l of spec.layers) { n += prev * l.units + l.units; prev = l.units; }
  return n;
}

export function validateSpec(spec: NetworkSpec): string | null {
  const int = (v: unknown) => typeof v === 'number' && Number.isInteger(v) && v >= 1;
  if (!spec || !int(spec.inputSize) || spec.inputSize > LIMITS.maxInputs) return `Input size must be 1–${LIMITS.maxInputs}.`;
  if (!Array.isArray(spec.layers) || spec.layers.length < 1 || spec.layers.length > LIMITS.maxLayers) return `A network needs 1–${LIMITS.maxLayers} layers.`;
  for (let i = 0; i < spec.layers.length; i++) {
    const l = spec.layers[i];
    if (!int(l.units) || l.units > LIMITS.maxUnits) return `Layer ${i + 1}: units must be 1–${LIMITS.maxUnits}.`;
    if (!ACTIVATIONS.includes(l.activation)) return `Layer ${i + 1}: unknown activation "${l.activation}".`;
  }
  if (spec.layers[spec.layers.length - 1].units > LIMITS.maxOutputs) return `Output layer is limited to ${LIMITS.maxOutputs} units.`;
  if (countParams(spec) > LIMITS.maxParams) return `Too many parameters (limit ${LIMITS.maxParams.toLocaleString()}).`;
  return null;
}

function initWeight(kind: InitName, act: Activation, nIn: number, nOut: number, rng: RNG): number {
  if (kind === 'zeros') return 0;
  if (kind === 'uniform') return rng.uniform(-0.5, 0.5);
  const k = kind === 'auto' ? (act === 'relu' || act === 'leaky_relu' ? 'he' : 'xavier') : kind;
  if (k === 'he') return rng.normal() * Math.sqrt(2 / nIn);
  const lim = Math.sqrt(6 / (nIn + nOut));
  return rng.uniform(-lim, lim);
}

export class Network {
  spec: NetworkSpec;
  layers: Layer[] = [];

  constructor(spec: NetworkSpec, seed = 1) {
    const err = validateSpec(spec);
    if (err) throw new Error(err);
    this.spec = { inputSize: spec.inputSize, init: spec.init, layers: spec.layers.map(l => ({ ...l })) };
    const rng = new RNG(seed);
    let nIn = spec.inputSize;
    for (const l of spec.layers) {
      const nOut = l.units, n = nIn * nOut;
      const W = new Float64Array(n);
      for (let i = 0; i < n; i++) W[i] = initWeight(spec.init, l.activation, nIn, nOut, rng);
      this.layers.push({
        nIn, nOut, activation: l.activation, W, b: new Float64Array(nOut), mask: new Float64Array(n).fill(1),
        gW: new Float64Array(n), gb: new Float64Array(nOut),
        z: new Float64Array(nOut), a: new Float64Array(nOut), delta: new Float64Array(nOut), dA: new Float64Array(nOut),
        keep: new Float64Array(nOut).fill(1),
      });
      nIn = nOut;
    }
  }

  get outputSize(): number { return this.layers[this.layers.length - 1].nOut; }

  static fromState(s: NetworkState): Network {
    const net = new Network(s.spec, 1);
    net.layers.forEach((L, i) => {
      const w = s.weights?.[i], b = s.biases?.[i], m = s.masks?.[i];
      if (!w || w.length !== L.W.length || !b || b.length !== L.b.length) throw new Error(`Layer ${i + 1}: parameter shape does not match the architecture.`);
      if (!w.every(Number.isFinite) || !b.every(Number.isFinite)) throw new Error(`Layer ${i + 1}: parameters contain non-finite values.`);
      L.W.set(w); L.b.set(b);
      if (m) { if (m.length !== L.W.length) throw new Error(`Layer ${i + 1}: mask shape mismatch.`); L.mask.set(m.map(v => (v ? 1 : 0))); }
      for (let k = 0; k < L.W.length; k++) L.W[k] *= L.mask[k];
    });
    return net;
  }

  toState(): NetworkState {
    return {
      spec: { inputSize: this.spec.inputSize, init: this.spec.init, layers: this.spec.layers.map(l => ({ ...l })) },
      weights: this.layers.map(l => Array.from(l.W)),
      biases: this.layers.map(l => Array.from(l.b)),
      masks: this.layers.map(l => Array.from(l.mask)),
    };
  }

  /** Forward pass for one sample. `dropRng` enables inverted dropout on hidden layers. Returns the output buffer. */
  forward(x: ArrayLike<number>, dropout = 0, dropRng?: RNG): Float64Array {
    let input: ArrayLike<number> = x;
    const last = this.layers.length - 1;
    for (let l = 0; l <= last; l++) {
      const L = this.layers[l];
      const { nIn, nOut, W, b, z, a } = L;
      for (let o = 0, k = 0; o < nOut; o++) {
        let s = b[o];
        for (let i = 0; i < nIn; i++, k++) s += W[k] * input[i];
        z[o] = s;
      }
      activate(L.activation, z, a);
      if (dropout > 0 && dropRng && l < last) {
        for (let o = 0; o < nOut; o++) { L.keep[o] = dropRng.next() < dropout ? 0 : 1 / (1 - dropout); a[o] *= L.keep[o]; }
      } else L.keep.fill(1);
      input = a;
    }
    return this.layers[last].a;
  }

  zeroGrad(): void { for (const L of this.layers) { L.gW.fill(0); L.gb.fill(0); } }

  /** Backpropagates the sample last passed to forward(), accumulating scale·gradient. */
  backward(x: ArrayLike<number>, y: ArrayLike<number>, loss: LossName, scale = 1): void {
    const last = this.layers.length - 1;
    const out = this.layers[last];
    if (!fusedOutputDelta(loss, out.activation, out.a, y, out.delta)) {
      lossGrad(loss, out.a, y, out.dA);
      backActivate(out.activation, out.z, out.a, out.dA, out.delta);
    }
    for (let l = last; l >= 0; l--) {
      const L = this.layers[l];
      const input: ArrayLike<number> = l === 0 ? x : this.layers[l - 1].a;
      const { nIn, nOut, gW, gb, delta, mask } = L;
      for (let o = 0, k = 0; o < nOut; o++) {
        const d = delta[o] * scale;
        gb[o] += d;
        for (let i = 0; i < nIn; i++, k++) gW[k] += d * input[i] * mask[k];
      }
      if (l > 0) {
        const P = this.layers[l - 1];
        for (let i = 0; i < nIn; i++) {
          let s = 0;
          for (let o = 0; o < nOut; o++) s += L.W[o * nIn + i] * delta[o];
          P.dA[i] = s * P.keep[i];
        }
        // dropout scales the activation, so the derivative uses the pre-dropout value
        if (P.keep.some(v => v !== 1)) {
          const raw = new Float64Array(P.nOut);
          activate(P.activation, P.z, raw);
          backActivate(P.activation, P.z, raw, P.dA, P.delta);
        } else backActivate(P.activation, P.z, P.a, P.dA, P.delta);
      }
    }
  }

  loss(x: ArrayLike<number>, y: ArrayLike<number>, loss: LossName): number {
    return sampleLoss(loss, this.forward(x), y);
  }
}
