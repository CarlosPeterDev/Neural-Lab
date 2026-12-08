import { LIMITS } from '../core/types';
import type { Task } from '../core/trainer';
import type { Dataset } from './types';

export interface CsvTable { header: string[]; rows: string[][]; }

/** RFC-4180 style parser: quoted fields, escaped quotes, CRLF; delimiter auto-detected. */
export function parseCSV(text: string): CsvTable {
  text = text.replace(/^﻿/, '');
  const first = text.slice(0, text.indexOf('\n') >= 0 ? text.indexOf('\n') : text.length);
  const delim = [',', ';', '\t'].map(d => [d, first.split(d).length] as const).sort((a, b) => b[1] - a[1])[0][0];
  const rows: string[][] = [];
  let field = '', cur: string[] = [], quoted = false;
  const endField = () => { cur.push(field.trim()); field = ''; };
  const endRow = () => {
    endField();
    if (cur.some(v => v !== '')) rows.push(cur);
    cur = [];
    if (rows.length > LIMITS.maxRows + 1) throw new Error(`CSV is limited to ${LIMITS.maxRows.toLocaleString()} data rows.`);
  };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else quoted = false; }
      else field += c;
    } else if (c === '"' && field === '') quoted = true;
    else if (c === delim) endField();
    else if (c === '\n') endRow();
    else if (c !== '\r') field += c;
  }
  if (quoted) throw new Error('CSV has an unterminated quoted field.');
  if (field !== '' || cur.length) endRow();
  if (rows.length < 2) throw new Error('CSV needs a header row and at least one data row.');
  const header = rows[0].map((h, i) => h || `column_${i + 1}`);
  if (header.length < 2) throw new Error('CSV needs at least two columns (one feature and one label).');
  rows.slice(1).forEach((r, i) => { if (r.length !== header.length) throw new Error(`Row ${i + 2} has ${r.length} fields, expected ${header.length}.`); });
  return { header, rows: rows.slice(1) };
}

export const toNumber = (s: string): number | null => {
  if (s === '') return null;
  const v = Number(s);
  return Number.isFinite(v) ? v : null;
};

export function isNumericColumn(t: CsvTable, col: number): boolean {
  let any = false;
  for (const r of t.rows) { if (r[col] === '') continue; if (toNumber(r[col]) === null) return false; any = true; }
  return any;
}

export interface CsvSelection { features: number[]; label: number; task: Task; missing: 'drop' | 'mean'; name: string; }

export function datasetFromCSV(t: CsvTable, s: CsvSelection): { dataset: Dataset; dropped: number; imputed: number } {
  if (!s.features.length) throw new Error('Select at least one feature column.');
  if (s.features.length > LIMITS.maxInputs) throw new Error(`At most ${LIMITS.maxInputs} features are supported.`);
  if (s.features.includes(s.label)) throw new Error('The label column cannot also be a feature.');
  for (const f of s.features) if (!isNumericColumn(t, f)) throw new Error(`Feature "${t.header[f]}" is not numeric.`);
  if (s.task === 'regression' && !isNumericColumn(t, s.label)) throw new Error('A regression label must be numeric.');

  const means = s.features.map(f => {
    let sum = 0, n = 0;
    for (const r of t.rows) { const v = toNumber(r[f]); if (v !== null) { sum += v; n++; } }
    return sum / n;
  });
  const classNames = s.task === 'classification' ? [...new Set(t.rows.map(r => r[s.label]).filter(v => v !== ''))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) : [];
  if (s.task === 'classification') {
    if (classNames.length < 2) throw new Error('Classification needs at least two distinct labels.');
    if (classNames.length > LIMITS.maxOutputs) throw new Error(`Too many classes (${classNames.length}); limit is ${LIMITS.maxOutputs}.`);
  }
  const x: number[][] = [], y: number[] = [];
  let dropped = 0, imputed = 0;
  for (const r of t.rows) {
    const label = s.task === 'classification' ? (r[s.label] === '' ? null : classNames.indexOf(r[s.label])) : toNumber(r[s.label]);
    const feats = s.features.map(f => toNumber(r[f]));
    const missing = feats.filter(v => v === null).length;
    if (label === null || (missing && s.missing === 'drop')) { dropped++; continue; }
    imputed += missing;
    x.push(feats.map((v, i) => v ?? means[i]));
    y.push(label);
  }
  if (x.length < 4) throw new Error('Fewer than 4 usable rows after cleaning.');
  return { dataset: { name: s.name, task: s.task, featureNames: s.features.map(f => t.header[f]), targetName: t.header[s.label], classNames, x, y }, dropped, imputed };
}

export function datasetToCSV(d: Dataset): string {
  const q = (s: string) => (/[",\n;\t]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
  const lines = [[...d.featureNames, d.targetName].map(q).join(',')];
  d.x.forEach((r, i) => lines.push([...r.map(String), q(d.task === 'classification' ? d.classNames[d.y[i]] : String(d.y[i]))].join(',')));
  return lines.join('\n') + '\n';
}
