import { countParams } from '../core/network';
import { GENERATORS, type GeneratorId } from '../data/generators';
import { loadGenerator, newWorkspace, openExperiment, rename, saveExperiment, useApp } from '../state/store';
import { LABELS } from '../core/types';
import { Card, Stat } from '../ui/components';
import { TrainControls } from '../ui/TrainControls';
import { pct, fmt } from '../viz/canvas';
import { LineChart } from '../viz/LineChart';

export function Dashboard() {
  const s = useApp();
  const last = s.history[s.history.length - 1];
  const quick: GeneratorId[] = ['moons', 'xor', 'circles', 'spiral', 'clusters', 'sine'];
  return (
    <div className="grid two">
      <Card title="Current experiment" actions={<>
        <button onClick={() => saveExperiment()}>Save{s.dirty ? ' •' : ''}</button>
        <button onClick={newWorkspace}>New</button>
      </>}>
        <input className="title-input" aria-label="Experiment name" value={s.name} maxLength={120} onChange={e => rename(e.target.value)} />
        <div className="stats">
          <Stat label="Dataset" value={s.dataset.name} sub={`${s.dataset.x.length} rows · ${s.dataset.task}`} />
          <Stat label="Network" value={[s.network.spec.inputSize, ...s.network.spec.layers.map(l => l.units)].join('–')} sub={`${countParams(s.network.spec).toLocaleString()} parameters`} />
          <Stat label="Optimizer" value={LABELS[s.config.optimizer]} sub={`lr ${s.config.learningRate} · batch ${s.config.batchSize}`} />
          <Stat label={last?.valAcc != null ? 'Validation accuracy' : 'Validation loss'} value={last?.valAcc != null ? pct(last.valAcc) : fmt(last?.valLoss)} sub={last ? `epoch ${last.epoch}` : 'not trained yet'} />
        </div>
        <TrainControls compact />
        <LineChart title="Loss" series={[
          { name: 'train', points: s.history.map(h => [h.epoch, h.trainLoss]) },
          { name: 'validation', points: s.history.filter(h => h.valLoss !== null).map(h => [h.epoch, h.valLoss!]) },
        ]} />
      </Card>
      <div className="stack">
        <Card title="New to neural networks?">
          <p>Follow hands-on lessons from a single neuron up to Transformers.</p>
          <a className="button" href="#/learn">Open lessons</a>
        </Card>
        <Card title="Start from a dataset">
          <div className="chips">
            {quick.map(id => <button key={id} onClick={() => { loadGenerator(id, 300, id === 'sine' || id === 'spiral' ? 0.05 : 0.1); location.hash = '#/train'; }}>{GENERATORS[id].name}</button>)}
          </div>
          <p className="muted">Picking one adjusts the input and output layers and opens the training workspace.</p>
        </Card>
        <Card title="Workflow">
          <ol className="steps">
            <li><a href="#/data">Choose or import data</a></li>
            <li><a href="#/builder">Design the network</a></li>
            <li><a href="#/train">Train and watch it learn</a></li>
            <li><a href="#/inspect">Step through forward and backward passes</a></li>
            <li><a href="#/experiments">Save and compare runs</a></li>
            <li><a href="#/architectures">Try CNN, RNN, LSTM, GRU and Transformer</a></li>
          </ol>
        </Card>
        <Card title="Saved experiments">
          {s.experiments.length === 0 && <p className="muted">Nothing saved yet. Experiments stay in this browser.</p>}
          <ul className="list">
            {s.experiments.slice(0, 5).map(e => (
              <li key={e.id}><span><b>{e.name}</b><small className="muted">{e.dataset.name} · {e.runs.length} run(s) · {new Date(e.updatedAt).toLocaleDateString()}</small></span>
                <button onClick={() => openExperiment(e.id)}>Open</button></li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}
