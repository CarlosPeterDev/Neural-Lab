import { useMemo, useState } from 'react';
import { datasetFromCSV, datasetToCSV, isNumericColumn, parseCSV, type CsvTable } from '../data/csv';
import { GENERATORS, type GeneratorId } from '../data/generators';
import { applyScaler } from '../data/prepare';
import type { Dataset, NormKind } from '../data/types';
import type { Task } from '../core/trainer';
import { LIMITS } from '../core/types';
import { exportDataset, importDataset } from '../storage/schema';
import { loadGenerator, notify, prepared, setDataset, setPrep, showError, useApp } from '../state/store';
import { Card, Field, FileButton, Num, Select, Stat, download } from '../ui/components';
import { fmt } from '../viz/canvas';
import { DataPlot } from '../viz/DataPlot';
import { Histogram } from '../viz/Histogram';
import { Scatter3D } from '../viz/Scatter3D';

function Generator() {
  const [id, setId] = useState<GeneratorId>('moons');
  const [samples, setSamples] = useState(300);
  const [noise, setNoise] = useState(0.1);
  const [seed, setSeed] = useState(1);
  const [classes, setClasses] = useState(3);
  return (
    <Card title="Generate synthetic data" collapsible>
      <div className="row">
        <Field label="Type"><Select<GeneratorId> label="Generator" value={id} options={Object.keys(GENERATORS) as GeneratorId[]} labels={Object.fromEntries(Object.entries(GENERATORS).map(([k, v]) => [k, `${v.name} (${v.task})`]))} onChange={setId} /></Field>
        <Field label="Samples"><Num label="Samples" value={samples} min={4} max={5000} step={1} onCommit={v => setSamples(Math.round(v))} /></Field>
        <Field label="Noise"><Num label="Noise" value={noise} min={0} max={2} step={0.05} onCommit={setNoise} /></Field>
        <Field label="Seed"><Num label="Data seed" value={seed} step={1} onCommit={v => setSeed(Math.round(v))} /></Field>
        {GENERATORS[id].multi && <Field label="Classes"><Num label="Classes" value={classes} min={2} max={8} step={1} onCommit={v => setClasses(Math.round(v))} /></Field>}
      </div>
      <button className="primary" onClick={() => loadGenerator(id, samples, noise, seed, classes)}>Generate</button>
    </Card>
  );
}

function CsvImport() {
  const [table, setTable] = useState<CsvTable | null>(null);
  const [name, setName] = useState('');
  const [features, setFeatures] = useState<number[]>([]);
  const [label, setLabel] = useState(0);
  const [task, setTask] = useState<Task>('classification');
  const [missing, setMissing] = useState<'drop' | 'mean'>('drop');
  const [paste, setPaste] = useState('');
  const load = (text: string, file: string) => {
    try {
      const t = parseCSV(text);
      const last = t.header.length - 1;
      setTable(t); setName(file.replace(/\.[^.]+$/, ''));
      setLabel(last);
      setFeatures(t.header.map((_, i) => i).filter(i => i !== last && isNumericColumn(t, i)).slice(0, LIMITS.maxInputs));
      setTask(isNumericColumn(t, last) && new Set(t.rows.map(r => r[last])).size > 10 ? 'regression' : 'classification');
    } catch (e) { setTable(null); showError(e); }
  };
  return (
    <Card title="Import CSV or type your own" collapsible defaultOpen={false}>
      <div className="row"><FileButton accept=".csv,.tsv,.txt,text/csv" onText={load} onError={showError}>Choose CSV file</FileButton></div>
      <textarea aria-label="Paste CSV" placeholder={'…or paste CSV here:\nx1,x2,label\n0,0,a\n0,1,b'} value={paste} onChange={e => setPaste(e.target.value)} rows={4} />
      <button disabled={!paste.trim()} onClick={() => load(paste, 'custom.csv')}>Parse pasted text</button>
      {table && (
        <div className="csv-config">
          <p><b>{name}</b>: {table.rows.length} rows, {table.header.length} columns</p>
          <div className="row">
            <Field label="Label column"><select aria-label="Label column" value={label} onChange={e => { const v = Number(e.target.value); setLabel(v); setFeatures(f => f.filter(i => i !== v)); }}>{table.header.map((h, i) => <option key={i} value={i}>{h}</option>)}</select></Field>
            <Field label="Task"><Select<Task> label="Task" value={task} options={['classification', 'regression']} onChange={setTask} /></Field>
            <Field label="Missing values"><Select<'drop' | 'mean'> label="Missing values" value={missing} options={['drop', 'mean']} labels={{ drop: 'Drop row', mean: 'Fill with column mean' }} onChange={setMissing} /></Field>
          </div>
          <fieldset><legend>Feature columns</legend>
            {table.header.map((h, i) => i !== label && (
              <label key={i} className="check"><input type="checkbox" checked={features.includes(i)} disabled={!isNumericColumn(table, i)} onChange={e => setFeatures(e.target.checked ? [...features, i].sort((a, b) => a - b) : features.filter(f => f !== i))} /> {h}{!isNumericColumn(table, i) && <small className="muted"> (not numeric)</small>}</label>
            ))}
          </fieldset>
          <button className="primary" onClick={() => {
            try {
              const r = datasetFromCSV(table, { features, label, task, missing, name });
              setDataset(r.dataset);
              notify(`Loaded ${r.dataset.x.length} rows (${r.dropped} dropped, ${r.imputed} values filled).`);
              setTable(null); setPaste('');
            } catch (e) { showError(e); }
          }}>Use this data</button>
          <div className="table-wrap"><table><thead><tr>{table.header.map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
            <tbody>{table.rows.slice(0, 5).map((r, i) => <tr key={i}>{r.map((c, k) => <td key={k}>{c}</td>)}</tr>)}</tbody></table></div>
        </div>
      )}
    </Card>
  );
}

const empty = (task: Task): Dataset => ({ name: 'Custom points', task, featureNames: task === 'classification' ? ['x1', 'x2'] : ['x'], targetName: task === 'classification' ? 'class' : 'y', classNames: task === 'classification' ? ['class 0', 'class 1'] : [], x: [], y: [] });

export function DataLab() {
  const s = useApp();
  const d = s.dataset;
  const dims = d.featureNames.length;
  const [fx, setFx] = useState(0);
  const [fy, setFy] = useState(1);
  const [paint, setPaint] = useState(0);
  const [editing, setEditing] = useState(false);
  const [page, setPage] = useState(0);
  const [normalised, setNormalised] = useState(false);
  const p = useMemo(prepared, [s.dataset, s.prep, s.network.spec]);
  const heldOut = useMemo(() => new Set(p ? [...p.indices.val, ...p.indices.test] : []), [p]);
  const canPaint = (d.task === 'classification' && dims === 2) || (d.task === 'regression' && dims === 1);

  const add = (a: number, b: number) => {
    const round = (v: number) => Number(v.toFixed(3));
    const next: Dataset = d.task === 'classification'
      ? { ...d, x: [...d.x, [round(a), round(b)]], y: [...d.y, Math.min(paint, d.classNames.length - 1)] }
      : { ...d, x: [...d.x, [round(a)]], y: [...d.y, round(b)] };
    setDataset(next, false);
  };
  const startCustom = (task: Task) => {
    const base = empty(task);
    // seed with a few points so the plot has a sensible scale to tap into
    if (task === 'classification') { base.x = [[-1, -1], [1, 1], [-1, 1], [1, -1]]; base.y = [0, 0, 1, 1]; }
    else { base.x = [[-1], [0], [1]]; base.y = [-1, 0.5, 1]; }
    setDataset(base); setEditing(true);
  };

  const column = (j: number) => d.x.map((r, i) => (normalised && p ? applyScaler(p.xScaler, d.x[i])[j] : r[j]));
  const three = dims >= 3 || (d.task === 'regression' && dims === 2);
  const points3d: [number, number, number][] = three ? d.x.map((r, i) => (dims >= 3 ? [r[0], r[1], r[2]] : [r[0], d.y[i], r[1]])) : [];
  const pages = Math.max(1, Math.ceil(d.x.length / 20));
  const pg = Math.min(page, pages - 1);

  return (
    <div className="grid two">
      <div className="stack">
        <Card title={d.name} actions={<span className="badge">{d.task}</span>}>
          <div className="stats">
            <Stat label="Rows" value={d.x.length} />
            <Stat label="Features" value={dims} />
            <Stat label="Train / val / test" value={p ? `${p.train.x.rows} / ${p.val.x.rows} / ${p.test.x.rows}` : '—'} />
            {d.task === 'classification' && <Stat label="Classes" value={d.classNames.length} sub={d.classNames.map((c, i) => `${c}: ${d.y.filter(v => v === i).length}`).join(' · ')} />}
          </div>
          {dims > 2 && (
            <div className="row">
              <Field label="X axis"><select aria-label="X axis" value={fx} onChange={e => setFx(Number(e.target.value))}>{d.featureNames.map((n, i) => <option key={i} value={i}>{n}</option>)}</select></Field>
              <Field label="Y axis"><select aria-label="Y axis" value={fy} onChange={e => setFy(Number(e.target.value))}>{d.featureNames.map((n, i) => <option key={i} value={i}>{n}</option>)}</select></Field>
            </div>
          )}
          <DataPlot dataset={d} heldOut={heldOut} featureX={fx} featureY={fy} onAdd={editing && canPaint ? add : undefined} />
          <p className="muted">Filled points are training data; hollow points are held out.</p>
          <div className="row">
            <button onClick={() => startCustom('classification')}>New 2-class set</button>
            <button onClick={() => startCustom('regression')}>New regression set</button>
            {canPaint && <button className={editing ? 'primary' : ''} aria-pressed={editing} onClick={() => setEditing(!editing)}>{editing ? 'Done adding' : 'Tap to add points'}</button>}
            {editing && d.x.length > 0 && <button onClick={() => setDataset({ ...d, x: d.x.slice(0, -1), y: d.y.slice(0, -1) }, false)}>Undo point</button>}
            {editing && <button onClick={() => setDataset({ ...d, x: [], y: [] }, false)}>Clear</button>}
          </div>
          {editing && d.task === 'classification' && (
            <div className="chips">
              {d.classNames.map((c, i) => <button key={i} aria-pressed={paint === i} className={paint === i ? 'primary' : ''} onClick={() => setPaint(i)}><i className="dot" style={{ background: `var(--s${(i % 8) + 1})` }} /> {c}</button>)}
              {d.classNames.length < 8 && <button onClick={() => { setDataset({ ...d, classNames: [...d.classNames, `class ${d.classNames.length}`] }); setPaint(d.classNames.length); }}>+ class</button>}
            </div>
          )}
        </Card>
        {three && <Card title="3-D view" collapsible>
          <Scatter3D points={points3d} colorIndex={d.task === 'classification' ? d.y : d.y.map(() => 0)} labels={dims >= 3 ? [d.featureNames[0], d.featureNames[1], d.featureNames[2]] : [d.featureNames[0], d.targetName, d.featureNames[1]]} />
          <p className="muted">Drag to rotate.</p>
        </Card>}
        <Card title="Rows" collapsible defaultOpen={false}>
          <div className="table-wrap"><table>
            <thead><tr><th>#</th>{d.featureNames.map(n => <th key={n}>{n}</th>)}<th>{d.targetName}</th><th /></tr></thead>
            <tbody>
              {d.x.slice(pg * 20, pg * 20 + 20).map((r, k) => {
                const i = pg * 20 + k;
                const update = (patch: Partial<Dataset>) => setDataset({ ...d, ...patch }, false);
                return (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    {r.map((v, j) => <td key={j}><Num label={`row ${i + 1} ${d.featureNames[j]}`} value={v} onCommit={n => update({ x: d.x.map((row, a) => (a === i ? row.map((c, b) => (b === j ? n : c)) : row)) })} /></td>)}
                    <td>{d.task === 'classification'
                      ? <select aria-label={`row ${i + 1} label`} value={d.y[i]} onChange={e => update({ y: d.y.map((v, a) => (a === i ? Number(e.target.value) : v)) })}>{d.classNames.map((c, n) => <option key={n} value={n}>{c}</option>)}</select>
                      : <Num label={`row ${i + 1} target`} value={d.y[i]} onCommit={n => update({ y: d.y.map((v, a) => (a === i ? n : v)) })} />}</td>
                    <td><button aria-label={`delete row ${i + 1}`} onClick={() => update({ x: d.x.filter((_, a) => a !== i), y: d.y.filter((_, a) => a !== i) })}>✕</button></td>
                  </tr>
                );
              })}
            </tbody>
          </table></div>
          <div className="row">
            <button disabled={pg === 0} onClick={() => setPage(pg - 1)}>‹ Prev</button>
            <span className="muted">page {pg + 1} / {pages}</span>
            <button disabled={pg >= pages - 1} onClick={() => setPage(pg + 1)}>Next ›</button>
            <button disabled={d.x.length >= LIMITS.maxRows} onClick={() => { setDataset({ ...d, x: [...d.x, d.featureNames.map(() => 0)], y: [...d.y, 0] }, false); setPage(Math.floor(d.x.length / 20)); }}>+ Row</button>
          </div>
        </Card>
      </div>
      <div className="stack">
        <Generator />
        <CsvImport />
        <Card title="Split and preprocessing" collapsible>
          <div className="row">
            <Field label="Validation %"><Num label="Validation percent" value={Math.round(s.prep.valFraction * 100)} min={0} max={50} onCommit={v => setPrep({ valFraction: v / 100 })} /></Field>
            <Field label="Test %"><Num label="Test percent" value={Math.round(s.prep.testFraction * 100)} min={0} max={40} onCommit={v => setPrep({ testFraction: v / 100 })} /></Field>
            <Field label="Split seed"><Num label="Split seed" value={s.prep.seed} step={1} onCommit={v => setPrep({ seed: Math.round(v) })} /></Field>
            <Field label="Normalise features"><Select<NormKind> label="Normalisation" value={s.prep.normalize} options={['none', 'standard', 'minmax']} labels={{ none: 'None', standard: 'Standardise (mean 0, sd 1)', minmax: 'Min–max [0, 1]' }} onChange={normalize => setPrep({ normalize })} /></Field>
          </div>
          {d.task === 'regression' && <label className="check"><input type="checkbox" checked={s.prep.normalizeTarget} onChange={e => setPrep({ normalizeTarget: e.target.checked })} /> Standardise the target (losses are then in standardised units)</label>}
          <p className="muted">Scaling statistics come from the training rows only.</p>
        </Card>
        <Card title="Distributions" collapsible>
          <label className="check"><input type="checkbox" checked={normalised} onChange={e => setNormalised(e.target.checked)} /> Show after normalisation</label>
          {d.featureNames.slice(0, 8).map((n, j) => <Histogram key={n + j} title={n} values={column(j)} color={1} />)}
          {dims > 8 && <p className="muted">First 8 of {dims} features shown.</p>}
          <Histogram title={d.targetName} values={d.y} bins={d.task === 'classification' ? Math.max(2, d.classNames.length) : 24} color={2} />
          <div className="table-wrap"><table>
            <thead><tr><th>feature</th><th>min</th><th>mean</th><th>max</th></tr></thead>
            <tbody>{d.featureNames.map((n, j) => { const c = d.x.map(r => r[j]); return <tr key={j}><td>{n}</td><td>{fmt(c.reduce((a, b) => Math.min(a, b), Infinity))}</td><td>{fmt(c.reduce((a, b) => a + b, 0) / c.length)}</td><td>{fmt(c.reduce((a, b) => Math.max(a, b), -Infinity))}</td></tr>; })}</tbody>
          </table></div>
        </Card>
        <Card title="Export / import" collapsible>
          <div className="row">
            <button onClick={() => download(`${d.name}.csv`, datasetToCSV(d), 'text/csv')}>Export CSV</button>
            <button onClick={() => download(`${d.name}.dataset.json`, exportDataset(d))}>Export JSON</button>
            <FileButton accept=".json,application/json" onError={showError} onText={t => { try { setDataset(importDataset(t)); notify('Dataset imported.'); } catch (e) { showError(e); } }}>Import JSON</FileButton>
          </div>
        </Card>
      </div>
    </div>
  );
}
