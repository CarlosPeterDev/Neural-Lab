/** Pure operations on the workspace network. */
import { Network, validateSpec } from '../core/network';
import { validateLossPairing } from '../core/losses';
import { LIMITS, type LayerSpec, type LossName, type NetworkSpec, type NetworkState } from '../core/types';
import type { Dataset } from '../data/types';

/** Builds parameters for a new spec, keeping overlapping weights from the previous network. */
export function reshapeState(old: NetworkState | null, spec: NetworkSpec, seed: number): NetworkState {
  const err = validateSpec(spec);
  if (err) throw new Error(err);
  const next = new Network(spec, seed).toState();
  if (!old) return next;
  let oldIn = old.spec.inputSize, newIn = spec.inputSize;
  for (let l = 0; l < Math.min(old.spec.layers.length, spec.layers.length); l++) {
    const oo = old.spec.layers[l].units, no = spec.layers[l].units;
    for (let o = 0; o < Math.min(oo, no); o++) {
      next.biases[l][o] = old.biases[l][o];
      for (let i = 0; i < Math.min(oldIn, newIn); i++) {
        next.weights[l][o * newIn + i] = old.weights[l][o * oldIn + i];
        next.masks[l][o * newIn + i] = old.masks[l][o * oldIn + i];
      }
    }
    oldIn = oo; newIn = no;
  }
  return next;
}

/** Adjusts input size, output layer and loss so the network can train on the dataset. */
export function fitSpec(spec: NetworkSpec, d: Dataset): { spec: NetworkSpec; loss: LossName } {
  const inputSize = Math.min(d.featureNames.length, LIMITS.maxInputs);
  const layers: LayerSpec[] = spec.layers.slice(0, -1).map(l => ({ ...l, activation: l.activation === 'softmax' ? 'tanh' : l.activation }));
  let loss: LossName;
  if (d.task === 'regression') { layers.push({ units: 1, activation: 'linear' }); loss = 'mse'; }
  else if (d.classNames.length === 2) { layers.push({ units: 1, activation: 'sigmoid' }); loss = 'bce'; }
  else { layers.push({ units: d.classNames.length, activation: 'softmax' }); loss = 'cce'; }
  return { spec: { inputSize, init: spec.init, layers }, loss };
}

/** Returns a human-readable reason the network cannot train on this data, or null. */
export function compatibility(state: NetworkState, d: Dataset, loss: LossName): string | null {
  const s = state.spec, out = s.layers[s.layers.length - 1];
  if (d.x.length < 2) return 'The dataset needs at least 2 points. Add some in the Data lab.';
  if (s.inputSize !== d.featureNames.length) return `Network has ${s.inputSize} inputs; dataset has ${d.featureNames.length} features.`;
  if (d.task === 'regression' && out.units !== 1) return 'Regression needs exactly 1 output unit.';
  if (d.task === 'classification' && out.units !== d.classNames.length && !(out.units === 1 && d.classNames.length === 2))
    return `Network has ${out.units} outputs; dataset has ${d.classNames.length} classes.`;
  if (d.task === 'regression' && loss !== 'mse') return 'Regression needs Mean Squared Error.';
  return validateLossPairing(loss, out.activation, out.units);
}
