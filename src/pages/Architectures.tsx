import { ARCH_LABELS, type ArchName } from '../adv/models';
import { ARCH_TASKS, validateAdv, type AdvConfig } from '../adv/session';
import { SHAPE_NAMES, TASKS, type TaskId } from '../adv/tasks';
import { LABELS, OPTIMIZERS, type OptimizerName } from '../core/types';
import { defaultAdvConfig } from '../adv/session';
import { advExample, advPause, advReset, advStart, advStep, advStop, saveAdvRun, setAdvConfig, useAdv } from '../state/adv';
import { Card, Field, Num, Select, Stat } from '../ui/components';
import { fmt, pct } from '../viz/canvas';
import { Heatmap } from '../viz/Heatmap';
import { LineChart } from '../viz/LineChart';

const ABOUT: Record<ArchName, string> = {
  cnn: 'Two 3×3 convolution layers with ReLU and 2×2 max pooling, then a dense softmax classifier.',
  rnn: 'A single tanh recurrent layer, backpropagated through time.',
  lstm: 'Long short-term memory with forget, input and output gates.',
  gru: 'Gated recurrent unit with update and reset gates.',
  transformer: 'Token and position embeddings, pre-norm multi-head self-attention blocks with a feed-forward layer, per-position softmax.',
};

export function Architectures() {
  const a = useAdv();
  const c = a.config;
  const task = TASKS[c.task];
  const running = a.status === 'running' || a.status === 'starting';
  const problem = validateAdv(c);
  const set = (p: Partial<AdvConfig>) => setAdvConfig({ ...c, ...p });
  const int = (k: keyof AdvConfig, label: string, min: number, max: number) => (
    <Field label={label}><Num label={label} value={c[k] as number} min={min} max={max} step={1} onCommit={v => set({ [k]: Math.round(v) })} /></Field>
  );
  const lastVal = [...a.history].reverse().find(h => h.valLoss !== null);
  const ex = a.example;
  const show = (v: number) => (c.task === 'shapes' ? SHAPE_NAMES[v] : c.task === 'recall' ? (v ? '+1' : '−1') : fmt(v, 3));
  return (
    <div className="grid two">
      <div className="stack">
        <Card title="Architecture">
          <div className="chips">
            {(Object.keys(ARCH_LABELS) as ArchName[]).map(n => <button key={n} className={c.arch === n ? 'primary' : ''} aria-pressed={c.arch === n} onClick={() => setAdvConfig(defaultAdvConfig(n))}>{ARCH_LABELS[n]}</button>)}
          </div>
          <p>{ABOUT[c.arch]}</p>
          <Field label="Task"><Select<TaskId> label="Task" value={c.task} options={ARCH_TASKS[c.arch]} labels={Object.fromEntries(Object.entries(TASKS).map(([k, v]) => [k, v.name]))} onChange={t => set({ task: t })} /></Field>
          <p className="muted">{task.description} These are built-in synthetic tasks; custom datasets are not supported for these architectures.</p>
          <div className="row">
            {c.arch === 'cnn' && int('filters', 'Conv1 filters', 2, 8)}
            {['rnn', 'lstm', 'gru'].includes(c.arch) && int('hidden', 'Hidden units', 2, 64)}
            {c.arch !== 'cnn' && int('seqLen', 'Sequence length', 2, 30)}
            {c.arch === 'transformer' && <>{int('vocab', 'Vocabulary', 2, 12)}{int('dim', 'Model dim', 4, 64)}{int('heads', 'Heads', 1, 4)}{int('blocks', 'Blocks', 1, 2)}</>}
            {c.arch !== 'transformer' && <Field label="Noise"><Num label="Noise" value={c.noise} min={0} max={1} step={0.05} onCommit={noise => set({ noise })} /></Field>}
            <Field label="Optimizer"><Select<OptimizerName> label="Optimizer" value={c.optimizer} options={OPTIMIZERS} labels={LABELS} onChange={optimizer => set({ optimizer })} /></Field>
            <Field label="Learning rate"><Num label="Learning rate" value={c.learningRate} min={0.00001} max={1} onCommit={learningRate => set({ learningRate })} /></Field>
            {int('batchSize', 'Batch size', 1, 64)}
            {int('steps', 'Training steps', 1, 5000)}
            {int('seed', 'Seed', 0, 1000000)}
          </div>
        </Card>
        <Card title="Training">
          {problem && <div className="warn">{problem}</div>}
          <div className="row">
            {running ? <button className="primary" onClick={advPause}>❚❚ Pause</button> : <button className="primary" disabled={!!problem} onClick={advStart}>▶ {a.status === 'paused' ? 'Resume' : a.status === 'done' || a.status === 'stopped' ? 'Restart' : 'Train'}</button>}
            <button onClick={advStep} disabled={running || !!problem}>Step</button>
            <button onClick={advStop} disabled={!running && a.status !== 'paused'}>■ Stop</button>
            <button onClick={advReset}>↺ Reset</button>
            <button disabled={!a.history.length || running} onClick={() => saveAdvRun(`${ARCH_LABELS[c.arch]} · ${task.name} · seed ${c.seed}`)}>Save run</button>
          </div>
          <progress max={c.steps} value={a.step} aria-label="training progress" />
          <small className="muted" data-testid="adv-status">{a.status} · step {a.step}/{c.steps}</small>
          <div className="stats">
            <Stat label="Parameters" value={a.paramCount ? a.paramCount.toLocaleString() : '—'} />
            <Stat label="Held-out loss" value={fmt(lastVal?.valLoss)} />
            {task.kind !== 'regression' && <Stat label={c.arch === 'transformer' ? 'Held-out token accuracy' : 'Held-out accuracy'} value={pct(lastVal?.valAcc)} />}
          </div>
          <LineChart title="Loss" log xLabel="step" series={[
            { name: 'batch', points: a.history.map(h => [h.step, h.loss]) },
            { name: 'held-out', points: a.history.flatMap(h => (h.valLoss === null ? [] : [[h.step, h.valLoss] as [number, number]])) },
          ]} />
          {task.kind !== 'regression' && <LineChart title="Held-out accuracy" xLabel="step" series={[{ name: 'accuracy', color: 2, points: a.history.flatMap(h => (h.valAcc === null ? [] : [[h.step, h.valAcc] as [number, number]])) }]} />}
          <LineChart title="Gradient norm (before clipping at 5)" log xLabel="step" series={[{ name: 'norm', color: 3, points: a.history.map(h => [h.step, h.gradNorm]) }]} height={120} />
        </Card>
      </div>
      <div className="stack">
        <Card title="Look inside: one held-out example" actions={<button onClick={() => advExample(a.exampleIndex + 1)} disabled={!ex || running}>Next example</button>}>
          {!ex && <p className="muted">Press Train or Step to build the model and see its activations.</p>}
          {ex && <>
            {c.task === 'shapes' && <><Heatmap rows={8} cols={8} values={ex.input} signed={false} size={160} /><p>True: <b>{show(ex.target[0])}</b> · predicted: <b>{show(ex.prediction[0])}</b> · {ex.probs.map((p, i) => `${SHAPE_NAMES[i]} ${(p * 100).toFixed(0)}%`).join(', ')}</p></>}
            {(c.task === 'recall' || c.task === 'sine') && <>
              <LineChart title="Input sequence" xLabel="step" series={[{ name: 'x', points: ex.input.map((v, i) => [i, v]) }]} height={120} />
              <p>Target: <b>{show(ex.target[0])}</b> · predicted: <b>{show(ex.prediction[0])}</b></p>
            </>}
            {task.kind === 'tokens' && <div className="table-wrap"><table className="tokens"><tbody>
              <tr><th>input</th>{ex.input.map((v, i) => <td key={i}>{v}</td>)}</tr>
              <tr><th>target</th>{ex.target.map((v, i) => <td key={i}>{v}</td>)}</tr>
              <tr><th>output</th>{ex.prediction.map((v, i) => <td key={i} className={v === ex.target[i] ? 'diag' : 'miss'}>{v}</td>)}</tr>
            </tbody></table></div>}
            <div className="maps">
              {ex.inspect.map(m => <figure key={m.title}><Heatmap rows={m.rows} cols={m.cols} values={m.values} signed={m.signed} size={m.title.startsWith('Hidden') ? 300 : m.title.includes('attention') ? 180 : 96} /><figcaption>{m.title}</figcaption></figure>)}
            </div>
          </>}
        </Card>
        {a.weights && <Card title="Weights" collapsible defaultOpen={false}>
          <div className="maps">
            {a.weights.map(w => <figure key={w.name}><Heatmap rows={w.rows} cols={w.cols} values={w.data} signed size={140} /><figcaption>{w.name} ({w.rows}×{w.cols})</figcaption></figure>)}
          </div>
        </Card>}
      </div>
    </div>
  );
}
