import { sampleLoss, validateLossPairing } from './losses';
import { Network } from './network';
import type { LossName, NetworkState } from './types';

export interface LayerTrace {
  input: number[]; z: number[]; a: number[]; delta: number[]; gW: number[]; gb: number[];
  /** dLoss/da, the signal arriving at this layer from above (empty for a fused output). */
  W: number[]; b: number[];
}
export interface SampleTrace { x: number[]; y: number[]; output: number[]; loss: number; layers: LayerTrace[]; }

/** Records every intermediate value of one forward + backward pass. Does not modify the given state. */
export function traceSample(state: NetworkState, x: ArrayLike<number>, y: ArrayLike<number>, loss: LossName): SampleTrace {
  const net = Network.fromState(state);
  const err = validateLossPairing(loss, net.layers[net.layers.length - 1].activation, net.outputSize);
  if (err) throw new Error(err);
  const output = Array.from(net.forward(x));
  net.zeroGrad();
  net.backward(x, y, loss, 1);
  return {
    x: Array.from(x), y: Array.from(y), output, loss: sampleLoss(loss, output, y),
    layers: net.layers.map((L, l) => ({
      input: l === 0 ? Array.from(x) : Array.from(net.layers[l - 1].a),
      z: Array.from(L.z), a: Array.from(L.a), delta: Array.from(L.delta),
      gW: Array.from(L.gW), gb: Array.from(L.gb), W: Array.from(L.W), b: Array.from(L.b),
    })),
  };
}
