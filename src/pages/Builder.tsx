import { useState } from 'react';
import { countParams } from '../core/network';
import { ACTIVATIONS, LABELS, LIMITS, type Activation, type InitName, type LayerSpec } from '../core/types';
import { exportModel, importModel } from '../storage/schema';
import { compatibility } from '../state/model';
import { fitToDataset, notify, resetTraining, setConfig, setNetwork, setSpec, showError, useApp } from '../state/store';
import { Card, Field, FileButton, Num, Select, download } from '../ui/components';
import { NeuronPanel } from '../ui/NeuronPanel';
import { NetworkGraph, type Selection } from '../viz/NetworkGraph';

export function Builder() {
  const s = useApp();
  const spec = s.network.spec;
  const [selection, setSelection] = useState<Selection>(null);
  const problem = compatibility(s.network, s.dataset, s.config.loss);
  const setLayers = (layers: LayerSpec[]) => { setSelection(null); setSpec({ ...spec, layers }); };
  const patch = (i: number, p: Partial<LayerSpec>) => setLayers(spec.layers.map((l, k) => (k === i ? { ...l, ...p } : l)));
  const move = (i: number, d: number) => {
    const layers = [...spec.layers];
    [layers[i], layers[i + d]] = [layers[i + d], layers[i]];
    setLayers(layers);
  };
  let prev = spec.inputSize;
  return (
    <div className="grid wide-left">
      <div className="stack">
        <Card title="Network diagram" actions={<span className="badge">{countParams(spec).toLocaleString()} parameters</span>}>
          <NetworkGraph network={s.network} selection={selection} onSelect={setSelection} inputNames={s.dataset.featureNames.length === spec.inputSize ? s.dataset.featureNames : undefined} />
          <p className="legend-line"><i className="pos" /> positive weight <i className="neg" /> negative weight · thickness = magnitude · node tint = bias. Drag to pan, pinch or scroll to zoom.</p>
        </Card>
        <Card title="Selected neuron / connection" collapsible>
          <NeuronPanel network={s.network} selection={selection} onSelect={setSelection} />
        </Card>
      </div>
      <div className="stack">
        <Card title="Layers" collapsible>
          {problem && <div className="warn">{problem} <button onClick={fitToDataset}>Fit to dataset</button></div>}
          <div className="row">
            <Field label="Inputs"><Num label="Inputs" value={spec.inputSize} min={1} max={LIMITS.maxInputs} step={1} onCommit={v => setSpec({ ...spec, inputSize: Math.round(v) })} /></Field>
            <Field label="Initialisation"><Select<InitName> label="Initialisation" value={spec.init} options={['auto', 'xavier', 'he', 'uniform', 'zeros']} onChange={init => setSpec({ ...spec, init })} /></Field>
          </div>
          <ol className="layers">
            {spec.layers.map((l, i) => {
              const params = prev * l.units + l.units;
              prev = l.units;
              const output = i === spec.layers.length - 1;
              return (
                <li key={i}>
                  <div className="layer-head"><b>{output ? 'Output' : `Hidden ${i + 1}`}</b><span className="muted">{params} params</span></div>
                  <div className="row">
                    <Field label="Units"><Num label={`Layer ${i + 1} units`} value={l.units} min={1} max={output ? LIMITS.maxOutputs : LIMITS.maxUnits} step={1} onCommit={v => patch(i, { units: Math.round(v) })} /></Field>
                    <Field label="Activation"><Select<Activation> label={`Layer ${i + 1} activation`} value={l.activation} options={ACTIVATIONS} labels={LABELS} onChange={activation => patch(i, { activation })} /></Field>
                  </div>
                  <div className="row">
                    <button aria-label={`Move layer ${i + 1} up`} disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
                    <button aria-label={`Move layer ${i + 1} down`} disabled={output} onClick={() => move(i, 1)}>↓</button>
                    <button aria-label={`Remove layer ${i + 1}`} disabled={spec.layers.length === 1} onClick={() => setLayers(spec.layers.filter((_, k) => k !== i))}>Remove</button>
                  </div>
                </li>
              );
            })}
          </ol>
          <div className="row">
            <button disabled={spec.layers.length >= LIMITS.maxLayers} onClick={() => setLayers([...spec.layers.slice(0, -1), { units: 8, activation: 'relu' }, spec.layers[spec.layers.length - 1]])}>+ Add hidden layer</button>
            <button onClick={resetTraining}>Re-initialise weights</button>
          </div>
          <p className="muted">Changing the structure keeps overlapping weights and ends any live training session.</p>
        </Card>
        <Card title="Start from a preset" collapsible defaultOpen={false}>
          <div className="chips">
            {([['Logistic regression', []], ['Small (4)', [4]], ['Medium (8–8)', [8, 8]], ['Deep (16–16–16)', [16, 16, 16]], ['Wide (64)', [64]]] as [string, number[]][]).map(([name, hidden]) => (
              <button key={name} onClick={() => setLayers([...hidden.map(units => ({ units, activation: 'tanh' as const })), spec.layers[spec.layers.length - 1]])}>{name}</button>
            ))}
          </div>
        </Card>
        <Card title="Save / load configuration" collapsible>
          <div className="row">
            <button onClick={() => download(`${s.name}.model.json`, exportModel(s.network, s.config))}>Export model</button>
            <FileButton accept=".json,application/json" onError={showError} onText={t => {
              try { const m = importModel(t); setNetwork(m.network); setConfig(m.config); setSelection(null); notify('Model imported.'); } catch (e) { showError(e); }
            }}>Import model</FileButton>
          </div>
          <p className="muted">The file holds the architecture, weights, biases, removed connections and training settings.</p>
        </Card>
      </div>
    </div>
  );
}
