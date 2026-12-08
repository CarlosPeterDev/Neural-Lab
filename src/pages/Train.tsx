import { useMemo } from 'react';
import { Network, countParams } from '../core/network';
import { evaluate, row } from '../core/trainer';
import { LABELS, LOSSES, OPTIMIZERS, LIMITS, type LossName, type OptimizerName, type Schedule } from '../core/types';
import { computeBoundary } from '../data/boundary';
import { invertScaler } from '../data/prepare';
import { profileFor } from '../state/settings';
import { prepared, setConfig, useApp } from '../state/store';
import { Card, Field, Num, Select, Stat } from '../ui/components';
import { TrainControls } from '../ui/TrainControls';
import { fmt, pct, useCanvas } from '../viz/canvas';
import { DataPlot } from '../viz/DataPlot';
import { Histogram } from '../viz/Histogram';
import { LineChart, type Series } from '../viz/LineChart';

function Hyperparameters() {
  const { config: c, dataset, prep, network } = useApp();
  const ops = dataset.x.length * (1 - prep.valFraction - prep.testFraction) * countParams(network.spec) * c.epochs * 3;
  return (
    <Card title="Hyperparameters" collapsible defaultOpen={window.innerWidth > 900}>
      <div className="row">
        <Field label="Optimizer"><Select<OptimizerName> label="Optimizer" value={c.optimizer} options={OPTIMIZERS} labels={LABELS} onChange={optimizer => setConfig({ optimizer })} /></Field>
        <Field label="Loss"><Select<LossName> label="Loss function" value={c.loss} options={LOSSES} labels={LABELS} onChange={loss => setConfig({ loss })} /></Field>
        <Field label="Learning rate"><Num label="Learning rate" value={c.learningRate} min={0.000001} max={10} onCommit={learningRate => setConfig({ learningRate })} /></Field>
        <Field label="Batch size"><Num label="Batch size" value={c.batchSize} min={1} max={1024} step={1} onCommit={v => setConfig({ batchSize: Math.round(v) })} /></Field>
        <Field label="Epochs"><Num label="Epochs" value={c.epochs} min={1} max={LIMITS.maxEpochs} step={1} onCommit={v => setConfig({ epochs: Math.round(v) })} /></Field>
        <Field label="Random seed"><Num label="Random seed" value={c.seed} step={1} onCommit={v => setConfig({ seed: Math.round(v) })} /></Field>
        <Field label="LR schedule"><Select<Schedule> label="Learning rate schedule" value={c.schedule} options={['constant', 'step', 'exponential', 'cosine']} onChange={schedule => setConfig({ schedule })} /></Field>
        <Field label="L2"><Num label="L2" value={c.l2} min={0} max={1} step={0.001} onCommit={l2 => setConfig({ l2 })} /></Field>
        <Field label="L1"><Num label="L1" value={c.l1} min={0} max={1} step={0.001} onCommit={l1 => setConfig({ l1 })} /></Field>
        <Field label="Dropout"><Num label="Dropout" value={c.dropout} min={0} max={0.9} step={0.05} onCommit={dropout => setConfig({ dropout })} /></Field>
        <Field label="Gradient clip (0 = off)"><Num label="Gradient clip" value={c.clipNorm} min={0} onCommit={clipNorm => setConfig({ clipNorm })} /></Field>
        {c.optimizer === 'momentum' && <Field label="Momentum"><Num label="Momentum" value={c.momentum} min={0} max={0.999} onCommit={momentum => setConfig({ momentum })} /></Field>}
      </div>
      <p className="muted">Changing a setting ends the live session. The seed controls shuffling and dropout; use Reset to also re-initialise weights from it. The data split seed is in the Data lab.</p>
      {ops > 3e9 && <div className="warn">This is a heavy job (about {(ops / 1e9).toFixed(0)} billion operations). It can take many minutes on a phone; you can stop at any time.</div>}
    </Card>
  );
}

function PredictedVsActual({ actual, predicted }: { actual: number[]; predicted: number[] }) {
  const { ref } = useCanvas((g, w, h, c) => {
    const lo = Math.min(...actual, ...predicted), hi = Math.max(...actual, ...predicted), r = hi - lo || 1;
    const px = (v: number) => 8 + ((v - lo) / r) * (w - 16), py = (v: number) => h - 8 - ((v - lo) / r) * (h - 16);
    g.strokeStyle = c.muted; g.beginPath(); g.moveTo(px(lo), py(lo)); g.lineTo(px(hi), py(hi)); g.stroke();
    g.fillStyle = c.series[0];
    actual.forEach((a, i) => { g.beginPath(); g.arc(px(a), py(predicted[i]), 2.5, 0, 7); g.fill(); });
  });
  return <><canvas ref={ref} className="plot2d" role="img" aria-label="predicted versus actual" /><p className="muted">x: actual · y: predicted · a perfect model lies on the diagonal.</p></>;
}

function Predictions() {
  const s = useApp();
  const outputs = s.network.spec.layers[s.network.spec.layers.length - 1].units;
  const p = useMemo(prepared, [s.dataset, s.prep, outputs]);
  const view = useMemo(() => {
    if (!p) return null;
    try {
      const net = Network.fromState(s.network);
      if (net.spec.inputSize !== p.train.x.cols || net.outputSize !== p.train.y.cols) return null;
      const boundary = s.snapshot?.boundary ?? computeBoundary(net, s.dataset, p.xScaler, p.yScaler, profileFor(s.settings.quality).boundaryRes);
      const full = p.val.x.rows ? p.val : p.train;
      // this runs on the UI thread, so cap rows × parameters
      const n = Math.min(full.x.rows, 2000, Math.max(50, Math.floor(5e6 / countParams(s.network.spec))));
      const head = (m: typeof full.x) => ({ data: m.data.subarray(0, n * m.cols), rows: n, cols: m.cols });
      const split = { x: head(full.x), y: head(full.y) };
      const name = (p.val.x.rows ? 'validation' : 'training') + (n < full.x.rows ? ` (first ${n} rows)` : '');
      const metrics = evaluate(net, split, s.config.loss, s.dataset.task);
      const k = s.dataset.classNames.length;
      const confusion = s.dataset.task === 'classification' ? Array.from({ length: k }, () => new Array(k).fill(0)) : null;
      const actual: number[] = [], predicted: number[] = [];
      for (let i = 0; i < n; i++) {
        const out = net.forward(row(split.x, i)), y = row(split.y, i);
        if (confusion) {
          const arg = (v: ArrayLike<number>) => { if (v.length === 1) return v[0] >= 0.5 ? 1 : 0; let b = 0; for (let j = 1; j < v.length; j++) if (v[j] > v[b]) b = j; return b; };
          confusion[arg(y)][arg(out)]++;
        } else { actual.push(invertScaler(p.yScaler, y)[0]); predicted.push(invertScaler(p.yScaler, out)[0]); }
      }
      return { boundary, metrics, confusion, actual, predicted, name };
    } catch { return null; }
  }, [s.network, p, s.dataset, s.config.loss, s.settings.quality, s.snapshot]);
  const heldOut = useMemo(() => new Set(p ? [...p.indices.val, ...p.indices.test] : []), [p]);

  if (!view) return <Card title="Predictions"><p className="muted">The network does not match this dataset yet.</p></Card>;
  const title = view.boundary?.kind === 'grid' ? 'Decision boundary' : view.boundary?.kind === 'curve' ? 'Fitted curve' : 'Predictions';
  return (
    <Card title={title} collapsible>
      {view.boundary && <DataPlot dataset={s.dataset} boundary={view.boundary} heldOut={heldOut} />}
      {view.confusion ? (
        <div className="table-wrap">
          <table className="confusion">
            <caption>Confusion matrix on {view.name} data (rows = true, columns = predicted)</caption>
            <thead><tr><th />{s.dataset.classNames.map(c => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{view.confusion.map((r, i) => <tr key={i}><th>{s.dataset.classNames[i]}</th>{r.map((v, j) => <td key={j} className={i === j ? 'diag' : ''}>{v}</td>)}</tr>)}</tbody>
          </table>
        </div>
      ) : <PredictedVsActual actual={view.actual} predicted={view.predicted} />}
      <p className="muted">Current {view.name}: loss {fmt(view.metrics.loss)}{view.metrics.accuracy != null && ` · accuracy ${pct(view.metrics.accuracy)}`}{view.metrics.r2 != null && ` · R² ${fmt(view.metrics.r2, 3)}`}</p>
    </Card>
  );
}

export function Train() {
  const s = useApp();
  const h = s.history;
  const last = h[h.length - 1];
  const pts = (f: (r: typeof h[number]) => number | null): [number, number][] => h.flatMap(r => { const v = f(r); return v === null ? [] : [[r.epoch, v] as [number, number]]; });
  const perLayer = (key: 'gradNorm' | 'deltaNorm' | 'weightNorm'): Series[] => (last?.layers ?? []).map((_, l) => ({ name: `L${l + 1}`, points: pts(r => r.layers[l]?.[key] ?? null) }));
  return (
    <div className="grid two">
      <div className="stack">
        <Card className="sticky-controls">
          <TrainControls />
          <div className="stats">
            <Stat label="Train loss" value={fmt(last?.trainLoss)} />
            <Stat label="Val loss" value={fmt(last?.valLoss)} />
            {s.dataset.task === 'classification' && <Stat label="Train / val acc" value={`${pct(last?.trainAcc)} / ${pct(last?.valAcc)}`} />}
            <Stat label="Test (after run)" value={s.test ? (s.test.accuracy != null ? pct(s.test.accuracy) : `R² ${fmt(s.test.r2, 3)}`) : '—'} sub={s.test ? `loss ${fmt(s.test.loss)}` : undefined} />
          </div>
        </Card>
        <Hyperparameters />
        <Predictions />
      </div>
      <div className="stack">
        <Card title="Metrics" collapsible>
          <LineChart title="Loss" series={[{ name: 'train', points: pts(r => r.trainLoss) }, { name: 'validation', points: pts(r => r.valLoss) }]} />
          {s.dataset.task === 'classification' && <LineChart title="Accuracy" series={[{ name: 'train', points: pts(r => r.trainAcc) }, { name: 'validation', points: pts(r => r.valAcc) }]} />}
          <LineChart title="Learning rate" series={[{ name: 'lr', points: pts(r => r.lr), color: 3 }]} height={110} />
        </Card>
        <Card title="Gradients and parameter changes" collapsible>
          <LineChart title="Mean gradient norm per layer" log series={perLayer('gradNorm')} />
          <LineChart title="Parameter change per epoch ‖ΔW‖" log series={perLayer('deltaNorm')} />
          <LineChart title="Weight norm ‖W‖" series={perLayer('weightNorm')} />
        </Card>
        <Card title="Weight and bias distributions" collapsible defaultOpen={window.innerWidth > 900}>
          {s.network.weights.map((w, l) => (
            <div className="row hist-row" key={l}>
              <Histogram title={`L${l + 1} weights`} values={w.filter((_, k) => s.network.masks[l][k])} color={1} />
              <Histogram title={`L${l + 1} biases`} values={s.network.biases[l]} color={2} />
            </div>
          ))}
        </Card>
      </div>
    </div>
  );
}
