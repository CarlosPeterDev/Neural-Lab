import { useEffect, useRef, useState } from 'react';
import { countParams } from '../core/network';
import { LABELS, OPTIMIZERS } from '../core/types';
import { exportExperiment, exportModel, historyToCSV, importExperiment, type AdvRun, type Run } from '../storage/schema';
import { compatibility, reshapeState } from '../state/model';
import { addExperiment, addRuns, deleteExperiment, deleteRun, duplicateExperiment, getState, openExperiment, restoreRun, saveExperiment, showError, useApp } from '../state/store';
import { runJob } from '../state/sweep';
import { Card, Field, FileButton, Select, download } from '../ui/components';
import { fmt, pct } from '../viz/canvas';
import { LineChart } from '../viz/LineChart';

interface Row { key: string; label: string; run: Run; source: string; }

type SweepKind = 'optimizer' | 'learningRate' | 'batchSize' | 'architecture';
const SWEEP_DEFAULTS: Record<SweepKind, string> = { optimizer: 'sgd, momentum, rmsprop, adam', learningRate: '0.001, 0.01, 0.1', batchSize: '4, 16, 64', architecture: '4 | 8-8 | 16-16-16' };

function Sweep() {
  const s = useApp();
  const [kind, setKind] = useState<SweepKind>('optimizer');
  const [values, setValues] = useState(SWEEP_DEFAULTS.optimizer);
  const [progress, setProgress] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => () => abort.current?.abort(), []);

  const run = async () => {
    const st = getState();
    try {
      const list = values.split(kind === 'architecture' ? '|' : ',').map(v => v.trim()).filter(Boolean);
      if (list.length < 2 || list.length > 6) throw new Error('Enter between 2 and 6 values.');
      const base = st.network.spec;
      const jobs = list.map(v => {
        let spec = base, config = st.config;
        if (kind === 'optimizer') {
          if (!(OPTIMIZERS as string[]).includes(v)) throw new Error(`Unknown optimizer "${v}".`);
          config = { ...config, optimizer: v as typeof config.optimizer };
        } else if (kind === 'architecture') {
          const hidden = v.split('-').map(Number);
          if (hidden.some(n => !Number.isInteger(n) || n < 1)) throw new Error(`"${v}" is not a layer list such as 8-8.`);
          const activation = base.layers.length > 1 ? base.layers[0].activation : 'tanh';
          spec = { ...base, layers: [...hidden.map(units => ({ units, activation })), base.layers[base.layers.length - 1]] };
        } else {
          const n = Number(v);
          if (!(n > 0)) throw new Error(`"${v}" is not a positive number.`);
          config = { ...config, [kind]: n };
        }
        // every variant starts from the same seed so the comparison is fair
        const state = reshapeState(null, spec, config.seed);
        const problem = compatibility(state, st.dataset, config.loss);
        if (problem) throw new Error(problem);
        return { label: v, job: { state, config, dataset: st.dataset, prep: st.prep, boundaryRes: 0, snapshotMs: 250 } };
      });
      abort.current = new AbortController();
      setBusy(true);
      const done: Run[] = [];
      for (let i = 0; i < jobs.length; i++) {
        done.push(await runJob(jobs[i].job, e => setProgress(`Variant ${i + 1}/${jobs.length} (${jobs[i].label}): epoch ${e}/${jobs[i].job.config.epochs}`), abort.current.signal));
        addRuns([done[done.length - 1]]);
      }
      setProgress(`Finished ${done.length} runs. Tick them below to compare.`);
    } catch (e) {
      setProgress(null);
      showError(e);
    } finally { abort.current = null; setBusy(false); }
  };

  return (
    <Card title="Sweep: compare optimizers, hyperparameters or models" collapsible>
      <div className="row">
        <Field label="Vary"><Select<SweepKind> label="Vary" value={kind} options={['optimizer', 'learningRate', 'batchSize', 'architecture']} labels={{ optimizer: 'Optimizer', learningRate: 'Learning rate', batchSize: 'Batch size', architecture: 'Hidden layers' }} onChange={k => { setKind(k); setValues(SWEEP_DEFAULTS[k]); }} /></Field>
        <Field label={kind === 'architecture' ? 'Variants, separated by |' : 'Values, separated by commas'}><input aria-label="Sweep values" value={values} onChange={e => setValues(e.target.value)} /></Field>
      </div>
      <div className="row">
        <button className="primary" onClick={run} disabled={busy}>Run sweep</button>
        <button onClick={() => abort.current?.abort()} disabled={!busy}>Cancel</button>
      </div>
      {progress && <p role="status">{progress}</p>}
      <p className="muted">Leaving this page cancels a running sweep. Uses the current dataset, split, {s.config.epochs} epochs and seed {s.config.seed}. Each variant trains from freshly initialised weights.</p>
    </Card>
  );
}

const best = (r: Run) => r.history.reduce<number | null>((m, h) => (h.valLoss === null ? m : m === null ? h.valLoss : Math.min(m, h.valLoss)), null);
const last = (r: Run) => r.history[r.history.length - 1];
const arch = (r: Run) => [r.spec.inputSize, ...r.spec.layers.map(l => l.units)].join('–');

const COLUMNS: [string, (r: Run) => string][] = [
  ['Dataset', r => r.datasetName],
  ['Layers', arch],
  ['Hidden act.', r => (r.spec.layers.length > 1 ? LABELS[r.spec.layers[0].activation] : '—')],
  ['Params', r => String(countParams(r.spec))],
  ['Optimizer', r => LABELS[r.config.optimizer]],
  ['Learning rate', r => String(r.config.learningRate)],
  ['Batch', r => String(r.config.batchSize)],
  ['Loss fn', r => r.config.loss.toUpperCase()],
  ['L1 / L2 / dropout', r => `${r.config.l1} / ${r.config.l2} / ${r.config.dropout}`],
  ['Seed', r => String(r.config.seed)],
  ['Epochs run', r => `${last(r)?.epoch ?? 0} (${r.status})`],
  ['Final train loss', r => fmt(last(r)?.trainLoss)],
  ['Final val loss', r => fmt(last(r)?.valLoss)],
  ['Best val loss', r => fmt(best(r))],
  ['Final val acc', r => pct(last(r)?.valAcc)],
  ['Test loss', r => fmt(r.test?.loss)],
  ['Test acc / R²', r => (r.test?.accuracy != null ? pct(r.test.accuracy) : fmt(r.test?.r2, 3))],
  ['Compute time', r => `${(r.elapsedMs / 1000).toFixed(2)} s`],
];

export function Experiments({ advRuns, onDeleteAdv }: { advRuns: AdvRun[]; onDeleteAdv: (id: string) => void }) {
  const s = useApp();
  const [picked, setPicked] = useState<string[]>([]);
  const rows: Row[] = [
    ...s.runs.map((run, i) => ({ key: run.id, run, source: s.name, label: `${s.name} #${s.runs.length - i}` })),
    ...s.experiments.filter(e => e.id !== s.experimentId).flatMap(e => e.runs.map((run, i) => ({ key: `${e.id}:${run.id}`, run, source: e.name, label: `${e.name} #${e.runs.length - i}` }))),
  ];
  const chosen = rows.filter(r => picked.includes(r.key));
  const toggle = (k: string) => setPicked(p => (p.includes(k) ? p.filter(x => x !== k) : [...p, k].slice(-8)));
  const curve = (f: (h: Run['history'][number]) => number | null) => chosen.map((r, i) => ({ name: `R${i + 1}`, color: i, points: r.run.history.flatMap(h => { const v = f(h); return v === null ? [] : [[h.epoch, v] as [number, number]]; }) }));
  const [advPicked, setAdvPicked] = useState<string[]>([]);
  const adv = advRuns.filter(r => advPicked.includes(r.id));
  const short = (r: Row) => `${LABELS[r.run.config.optimizer]} · lr ${r.run.config.learningRate} · ${arch(r.run)}`;

  return (
    <div className="stack">
      <div className="grid two">
        <Card title="Saved experiments" actions={<>
          <button onClick={() => saveExperiment()}>Save current</button>
          <button onClick={() => saveExperiment(true)}>Save as new</button>
          <FileButton accept=".json,application/json" onError={showError} onText={t => { try { addExperiment(importExperiment(t)); } catch (e) { showError(e); } }}>Import</FileButton>
        </>}>
          {s.experiments.length === 0 && <p className="muted">Nothing saved yet. Experiments are stored in this browser only; export files to back them up.</p>}
          <ul className="list">
            {s.experiments.map(e => (
              <li key={e.id}>
                <span><b>{e.name}</b>{e.id === s.experimentId && <span className="badge">open</span>}<small className="muted">{e.dataset.name} · {e.runs.length} run(s) · {new Date(e.updatedAt).toLocaleString()}</small></span>
                <span className="actions">
                  <button onClick={() => openExperiment(e.id)}>Open</button>
                  <button onClick={() => duplicateExperiment(e.id)}>Duplicate</button>
                  <button onClick={() => download(`${e.name}.experiment.json`, exportExperiment(e))}>Export</button>
                  <button onClick={() => { if (confirm(`Delete “${e.name}”?`)) deleteExperiment(e.id); }}>Delete</button>
                </span>
              </li>
            ))}
          </ul>
        </Card>
        <Sweep />
      </div>
      <Card title="Training runs">
        {rows.length === 0 && <p className="muted">No runs yet. Train a network or run a sweep.</p>}
        <ul className="list">
          {rows.map(r => (
            <li key={r.key}>
              <label className="check"><input type="checkbox" checked={picked.includes(r.key)} onChange={() => toggle(r.key)} />
                <span><b>{r.label}</b><small className="muted">{short(r)} · {last(r.run)?.epoch} ep · val loss {fmt(last(r.run)?.valLoss)}{last(r.run)?.valAcc != null && ` · val acc ${pct(last(r.run).valAcc)}`}</small></span></label>
              <span className="actions">
                <button onClick={() => restoreRun(r.run)}>Load</button>
                <button onClick={() => download(`${r.label}.results.csv`, historyToCSV(r.run), 'text/csv')}>Results CSV</button>
                <button onClick={() => download(`${r.label}.model.json`, exportModel(r.run.finalState, r.run.config))}>Model JSON</button>
                {s.runs.some(x => x.id === r.run.id) && r.key === r.run.id && <button aria-label={`delete ${r.label}`} onClick={() => deleteRun(r.run.id)}>✕</button>}
              </span>
            </li>
          ))}
        </ul>
      </Card>
      {chosen.length > 0 && (
        <Card title={`Comparison (${chosen.length})`}>
          <div className="table-wrap">
            <table className="compare">
              <thead><tr><th>Metric</th>{chosen.map((r, i) => <th key={r.key}><i className="dot" style={{ background: `var(--s${i + 1})` }} /> R{i + 1}<small>{r.label}</small></th>)}</tr></thead>
              <tbody>{COLUMNS.map(([name, get]) => {
                const cells = chosen.map(r => get(r.run));
                return <tr key={name} className={new Set(cells).size > 1 ? 'differs' : ''}><th>{name}</th>{cells.map((c, i) => <td key={i}>{c}</td>)}</tr>;
              })}</tbody>
            </table>
          </div>
          <p className="muted">Highlighted rows differ between runs. Losses are only comparable across runs with the same dataset, split and loss function.</p>
          <div className="grid two">
            <LineChart title="Training loss" log series={curve(h => h.trainLoss)} />
            <LineChart title="Validation loss" log series={curve(h => h.valLoss)} />
            {chosen.some(r => last(r.run)?.valAcc != null) && <LineChart title="Validation accuracy" series={curve(h => h.valAcc)} />}
            <LineChart title="Learning rate" series={curve(h => h.lr)} />
          </div>
        </Card>
      )}
      {advRuns.length > 0 && (
        <Card title="Advanced architecture runs" collapsible>
          <ul className="list">
            {advRuns.map(r => (
              <li key={r.id}>
                <label className="check"><input type="checkbox" checked={advPicked.includes(r.id)} onChange={() => setAdvPicked(p => (p.includes(r.id) ? p.filter(x => x !== r.id) : [...p, r.id].slice(-8)))} />
                  <span><b>{r.name}</b><small className="muted">{r.paramCount} params · {r.history.length} steps</small></span></label>
                <span className="actions">
                  <button onClick={() => download(`${r.name}.json`, JSON.stringify({ kind: 'nnlab.advanced', version: 1, ...r }))}>Export</button>
                  <button onClick={() => onDeleteAdv(r.id)}>✕</button>
                </span>
              </li>
            ))}
          </ul>
          {adv.length > 0 && (
            <div className="grid two">
              <LineChart title="Batch loss" log xLabel="step" series={adv.map((r, i) => ({ name: r.name, color: i, points: r.history.map(h => [h.step, h.loss]) }))} />
              <LineChart title="Held-out loss" log xLabel="step" series={adv.map((r, i) => ({ name: r.name, color: i, points: r.history.flatMap(h => (h.valLoss === null ? [] : [[h.step, h.valLoss] as [number, number]])) }))} />
              <LineChart title="Held-out accuracy" xLabel="step" series={adv.map((r, i) => ({ name: r.name, color: i, points: r.history.flatMap(h => (h.valAcc === null ? [] : [[h.step, h.valAcc] as [number, number]])) }))} />
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
