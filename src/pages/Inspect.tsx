import { useEffect, useMemo, useState } from 'react';
import { setFlag } from '../learn/store';
import { traceSample, type SampleTrace } from '../core/trace';
import { LABELS } from '../core/types';
import { applyScaler, encodeTarget, invertScaler } from '../data/prepare';
import { compatibility } from '../state/model';
import { fitToDataset, prepared, stepTraining, useApp } from '../state/store';
import { Card, Field, Num, Stat } from '../ui/components';
import { NeuronPanel } from '../ui/NeuronPanel';
import { fmt } from '../viz/canvas';
import { DataPlot } from '../viz/DataPlot';
import { Heatmap } from '../viz/Heatmap';
import { NetworkGraph, type Selection } from '../viz/NetworkGraph';

type Op = { kind: 'input' } | { kind: 'forward'; layer: number } | { kind: 'loss' } | { kind: 'backward'; layer: number } | { kind: 'update' };

function Vector({ title, values, other }: { title: string; values: number[]; other?: { title: string; values: number[] }[] }) {
  const columns = [{ title, values }, ...(other ?? [])];
  const max = columns.map(c => Math.max(1e-12, ...c.values.map(Math.abs)));
  return (
    <div className="table-wrap">
      <table className="vector">
        <thead><tr><th>#</th>{columns.map(c => <th key={c.title}>{c.title}</th>)}</tr></thead>
        <tbody>
          {values.slice(0, 64).map((_, i) => (
            <tr key={i}><td>{i + 1}</td>{columns.map((c, k) => (
              <td key={c.title}><span className="bar" style={{ width: `${(Math.abs(c.values[i]) / max[k]) * 100}%`, background: c.values[i] >= 0 ? 'var(--pos)' : 'var(--neg)' }} /><code>{fmt(c.values[i], 5)}</code></td>
            ))}</tr>
          ))}
        </tbody>
      </table>
      {values.length > 64 && <p className="muted">First 64 of {values.length} shown.</p>}
    </div>
  );
}

function OpDetail({ op, trace, spec, lr }: { op: Op; trace: SampleTrace; spec: { activation: string }[]; lr: number }) {
  const L = trace.layers.length;
  if (op.kind === 'input') return <><p>The (normalised) sample enters the network.</p><Vector title="x" values={trace.x} /></>;
  if (op.kind === 'forward') {
    const t = trace.layers[op.layer];
    return <>
      <p><code>z = W·a + b</code>, then <code>a = {LABELS[spec[op.layer].activation]}(z)</code>. W is {t.z.length}×{t.input.length}.</p>
      <p className="muted">Neuron 1: z = {t.input.slice(0, 4).map((a, i) => `(${fmt(t.W[i], 3)})(${fmt(a, 3)})`).join(' + ')}{t.input.length > 4 ? ' + …' : ''} + ({fmt(t.b[0], 3)}) = <b>{fmt(t.z[0], 5)}</b></p>
      <Vector title="z (pre-activation)" values={t.z} other={[{ title: 'a (activation)', values: t.a }]} />
    </>;
  }
  if (op.kind === 'loss') return <>
    <p>The output is compared with the target. Loss = <b>{fmt(trace.loss, 6)}</b></p>
    <Vector title="prediction" values={trace.output} other={[{ title: 'target', values: trace.y }]} />
  </>;
  if (op.kind === 'backward') {
    const t = trace.layers[op.layer], out = op.layer === L - 1;
    return <>
      <p>{out ? <><code>δ = ∂L/∂z</code> from the loss and the output activation.</> : <><code>δ = f′(z) ⊙ (Wₙₑₓₜᵀ · δₙₑₓₜ)</code>: the error flows back through the next layer's weights.</>} Then <code>∂L/∂W = δ·aᵀ</code>, <code>∂L/∂b = δ</code>.</p>
      <Vector title="δ (error signal)" values={t.delta} />
      <p><b>∂L/∂W</b> <span className="muted">(rows = neurons, columns = inputs)</span></p>
      <Heatmap rows={t.z.length} cols={t.input.length} values={t.gW} signed size={260} />
    </>;
  }
  return <>
    <p>A plain gradient-descent update on this one sample would be <code>Δw = −lr · ∂L/∂w</code> with lr = {lr}. This is a preview; nothing changes. (Training averages gradients over a mini-batch and applies the selected optimizer.)</p>
    {trace.layers.map((t, l) => (
      <p key={l}>Layer {l + 1}: ‖∂L/∂W‖ = <code>{fmt(Math.hypot(...t.gW))}</code>, largest |Δw| = <code>{fmt(lr * t.gW.reduce((m, g) => Math.max(m, Math.abs(g)), 0))}</code></p>
    ))}
  </>;
}

export function Inspect() {
  const s = useApp();
  const [sample, setSample] = useState(0);
  const [step, setStep] = useState(0);
  const [selection, setSelection] = useState<Selection>({ kind: 'node', layer: 1, index: 0 });
  const index = Math.min(sample, Math.max(0, s.dataset.x.length - 1));
  // the last operation is index 2·layers + 2
  useEffect(() => { if (step >= 2 * s.network.spec.layers.length + 2) setFlag('inspected-update'); }, [step, s.network.spec.layers.length]);
  const problem = compatibility(s.network, s.dataset, s.config.loss);

  const result = useMemo(() => {
    if (problem) return null;
    const p = prepared();
    if (!p) return null;
    try {
      const x = applyScaler(p.xScaler, s.dataset.x[index]);
      const y = encodeTarget(s.dataset, s.dataset.y[index], p.outputSize, p.yScaler);
      const split = p.indices.train.includes(index) ? 'train' : p.indices.val.includes(index) ? 'validation' : 'test';
      return { trace: traceSample(s.network, x, y, s.config.loss), yScaler: p.yScaler, split };
    } catch { return null; }
  }, [s.network, s.dataset, s.prep, s.config.loss, index, problem]);

  if (problem || !result) return <Card title="Model inspector"><div className="warn">{problem ?? 'This sample cannot be traced.'} <button onClick={fitToDataset}>Fit network to dataset</button></div></Card>;
  const { trace } = result;
  const L = trace.layers.length;
  const ops: Op[] = [{ kind: 'input' }, ...trace.layers.map((_, l) => ({ kind: 'forward' as const, layer: l })), { kind: 'loss' }, ...trace.layers.map((_, l) => ({ kind: 'backward' as const, layer: L - 1 - l })), { kind: 'update' }];
  const at = Math.min(step, ops.length - 1);
  const op = ops[at];
  const title = op.kind === 'forward' ? `Forward: layer ${op.layer + 1}` : op.kind === 'backward' ? `Backward: layer ${op.layer + 1}` : op.kind === 'input' ? 'Input' : op.kind === 'loss' ? 'Loss' : 'Parameter update';

  // activations revealed so far in the diagram
  const revealed = op.kind === 'input' ? 0 : op.kind === 'forward' ? op.layer + 1 : L;
  const activations = [trace.x, ...trace.layers.map(t => t.a)].map((a, i) => (i <= revealed ? a : null)) as number[][];
  const running = s.status === 'running' || s.status === 'starting';

  return (
    <div className="grid wide-left">
      <div className="stack">
        <Card title="Step-by-step" actions={<span className="badge">{at + 1} / {ops.length}</span>}>
          <div className="row">
            <button onClick={() => setStep(0)} disabled={at === 0}>⏮</button>
            <button onClick={() => setStep(at - 1)} disabled={at === 0}>‹ Back</button>
            <button className="primary" onClick={() => setStep(at + 1)} disabled={at === ops.length - 1}>Next operation ›</button>
          </div>
          <div className="chips ops">
            {ops.map((o, i) => <button key={i} className={i === at ? 'primary' : ''} aria-label={`operation ${i + 1}`} onClick={() => setStep(i)}>{o.kind === 'forward' ? `F${o.layer + 1}` : o.kind === 'backward' ? `B${o.layer + 1}` : o.kind === 'input' ? 'x' : o.kind === 'loss' ? 'L' : 'Δ'}</button>)}
          </div>
          <h3>{title}</h3>
          <OpDetail op={op} trace={trace} spec={s.network.spec.layers} lr={s.config.learningRate} />
        </Card>
        <Card title="Activations on the network">
          <NetworkGraph network={s.network} selection={selection} onSelect={setSelection} activations={activations.map((a, i) => a ?? new Array(i === 0 ? trace.x.length : trace.layers[i - 1].a.length).fill(0))} />
          <p className="legend-line">Node tint and number = activation for this sample (layers not yet computed show 0).</p>
        </Card>
      </div>
      <div className="stack">
        <Card title="Sample">
          <div className="row">
            <Field label={`Row (1–${s.dataset.x.length})`}><Num label="Sample row" value={index + 1} min={1} max={s.dataset.x.length} step={1} onCommit={v => setSample(Math.round(v) - 1)} /></Field>
            <button onClick={() => setSample((index + 1) % s.dataset.x.length)}>Next row</button>
          </div>
          <div className="stats">
            <Stat label="Split" value={result.split} />
            <Stat label="Target" value={s.dataset.task === 'classification' ? s.dataset.classNames[s.dataset.y[index]] : fmt(s.dataset.y[index])} />
            <Stat label="Prediction" value={s.dataset.task === 'regression' ? fmt(invertScaler(result.yScaler, trace.output)[0]) : trace.output.length === 1 ? `${s.dataset.classNames[trace.output[0] >= 0.5 ? 1 : 0]}` : s.dataset.classNames[trace.output.indexOf(Math.max(...trace.output))]} sub={s.dataset.task === 'classification' ? `p = ${fmt(trace.output.length === 1 ? Math.max(trace.output[0], 1 - trace.output[0]) : Math.max(...trace.output), 3)}` : undefined} />
            <Stat label="Loss" value={fmt(trace.loss)} />
          </div>
          {s.dataset.featureNames.length <= 2 && <DataPlot dataset={s.dataset} highlight={index} height={200} />}
          <div className="row">
            <button onClick={() => stepTraining('batch')} disabled={running}>Apply one real training batch</button>
          </div>
          <p className="muted">Values above are recomputed from the new weights after each batch.</p>
        </Card>
        <Card title="Neuron inspection" collapsible>
          <NeuronPanel network={s.network} selection={selection} onSelect={setSelection}
            inputs={trace.layers.map(t => t.input)} z={trace.layers.map(t => t.z)}
            grads={{ w: trace.layers.map(t => t.gW), b: trace.layers.map(t => t.gb) }} />
        </Card>
      </div>
    </div>
  );
}
