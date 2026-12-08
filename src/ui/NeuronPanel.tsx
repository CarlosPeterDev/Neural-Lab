import { activate } from '../core/activations';
import { LABELS, type NetworkState } from '../core/types';
import { setParameter } from '../state/store';
import { fmt } from '../viz/canvas';
import type { Selection } from '../viz/NetworkGraph';
import { Num } from './components';

interface Props { network: NetworkState; selection: Selection; onSelect: (s: Selection) => void; inputs?: number[][]; z?: number[][]; grads?: { w: number[][]; b: number[][] }; editable?: boolean; }

/** Details of a selected neuron or connection. `inputs[l]` are the activations entering layer l. */
export function NeuronPanel({ network, selection, onSelect, inputs, z, grads, editable = true }: Props) {
  const sizes = [network.spec.inputSize, ...network.spec.layers.map(l => l.units)];
  const valid = selection && (selection.kind === 'node'
    ? selection.layer < sizes.length && selection.index < sizes[selection.layer]
    : selection.layer < network.spec.layers.length && selection.from < sizes[selection.layer] && selection.to < sizes[selection.layer + 1]);
  const picker = (
    <div className="row picker">
      <select aria-label="Layer" value={selection?.kind === 'node' ? selection.layer : ''} onChange={e => onSelect({ kind: 'node', layer: Number(e.target.value), index: 0 })}>
        <option value="" disabled>layer…</option>
        {sizes.map((_, l) => <option key={l} value={l}>{l === 0 ? 'Input layer' : `Layer ${l}`}</option>)}
      </select>
      {selection?.kind === 'node' && valid && (
        <select aria-label="Neuron" value={selection.index} onChange={e => onSelect({ ...selection, index: Number(e.target.value) })}>
          {Array.from({ length: sizes[selection.layer] }, (_, i) => <option key={i} value={i}>neuron {i + 1}</option>)}
        </select>
      )}
    </div>
  );
  if (!selection || !valid) return <div>{picker}<p className="muted">Tap a neuron or connection in the diagram, or choose one above.</p></div>;

  if (selection.kind === 'edge') {
    const { layer: l, from, to } = selection, k = to * sizes[l] + from;
    const on = network.masks[l][k] === 1;
    return (
      <div>
        {picker}
        <h3>Connection: layer {l} neuron {from + 1} → layer {l + 1} neuron {to + 1}</h3>
        <label className="field"><span>Weight</span><Num label="Weight" value={network.weights[l][k]} disabled={!editable || !on} onCommit={v => setParameter('weight', l, k, v)} /></label>
        {grads && <p>Last gradient ∂L/∂w = <code>{fmt(grads.w[l][k], 6)}</code></p>}
        {inputs && <p>Signal w·a = <code>{fmt(network.weights[l][k] * inputs[l][from], 6)}</code></p>}
        {editable && <button onClick={() => setParameter('mask', l, k, on ? 0 : 1)}>{on ? 'Remove connection' : 'Restore connection'}</button>}
      </div>
    );
  }

  const { layer, index } = selection;
  if (layer === 0) {
    return <div>{picker}<h3>Input {index + 1}</h3>{inputs && <p>Value (after normalisation): <code>{fmt(inputs[0][index], 6)}</code></p>}<p className="muted">Fans out to {sizes[1]} neuron(s).</p></div>;
  }
  const l = layer - 1, nIn = sizes[l], spec = network.spec.layers[l];
  let activation: number | null = null;
  if (z) { const a = new Float64Array(z[l].length); activate(spec.activation, Float64Array.from(z[l]), a); activation = a[index]; }
  const limit = 64;
  return (
    <div>
      {picker}
      <h3>Layer {layer}, neuron {index + 1} <span className="muted">({LABELS[spec.activation]})</span></h3>
      <label className="field"><span>Bias</span><Num label="Bias" value={network.biases[l][index]} disabled={!editable} onCommit={v => setParameter('bias', l, index, v)} /></label>
      {z && <p>z = Σ w·a + b = <code>{fmt(z[l][index], 6)}</code> → activation <code>{fmt(activation, 6)}</code></p>}
      {grads && <p>Last bias gradient: <code>{fmt(grads.b[l][index], 6)}</code></p>}
      <div className="table-wrap">
        <table>
          <thead><tr><th>from</th><th>weight</th>{inputs && <th>input a</th>}{inputs && <th>w·a</th>}{grads && <th>∂L/∂w</th>}{editable && <th>on</th>}</tr></thead>
          <tbody>
            {Array.from({ length: Math.min(nIn, limit) }, (_, i) => {
              const k = index * nIn + i, on = network.masks[l][k] === 1, w = network.weights[l][k];
              return (
                <tr key={i}>
                  <td><button className="link" onClick={() => onSelect({ kind: 'edge', layer: l, from: i, to: index })}>n{i + 1}</button></td>
                  <td>{editable ? <Num label={`weight from ${i + 1}`} value={w} disabled={!on} onCommit={v => setParameter('weight', l, k, v)} /> : fmt(w)}</td>
                  {inputs && <td>{fmt(inputs[l][i])}</td>}
                  {inputs && <td>{fmt(w * inputs[l][i])}</td>}
                  {grads && <td>{fmt(grads.w[l][k])}</td>}
                  {editable && <td><input type="checkbox" aria-label={`connection from ${i + 1}`} checked={on} onChange={() => setParameter('mask', l, k, on ? 0 : 1)} /></td>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {nIn > limit && <p className="muted">Showing the first {limit} of {nIn} incoming connections.</p>}
    </div>
  );
}
