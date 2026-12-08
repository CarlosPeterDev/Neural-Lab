import { RNG } from '../core/rng';
import type { Matrix, Split } from '../core/trainer';
import { LIMITS } from '../core/types';
import type { Dataset, PrepConfig } from './types';

export interface Scaler { offset: number[]; scale: number[]; }
export interface Prepared {
  train: Split; val: Split; test: Split;
  xScaler: Scaler; yScaler: Scaler;
  indices: { train: number[]; val: number[]; test: number[] };
  outputSize: number;
}

export function validateDataset(d: Dataset): string | null {
  if (!d || !Array.isArray(d.x) || !Array.isArray(d.y)) return 'Dataset is missing data.';
  if (d.task !== 'classification' && d.task !== 'regression') return 'Dataset task must be classification or regression.';
  if (!Array.isArray(d.featureNames) || !d.featureNames.length || d.featureNames.length > LIMITS.maxInputs) return `Dataset needs 1–${LIMITS.maxInputs} features.`;
  if (d.x.length !== d.y.length) return 'Feature and label counts differ.';
  if (d.x.length > LIMITS.maxRows) return `Datasets are limited to ${LIMITS.maxRows} rows.`;
  if (!Array.isArray(d.classNames)) return 'Dataset is missing class names.';
  if (d.task === 'classification' && (d.classNames.length < 2 || d.classNames.length > LIMITS.maxOutputs)) return `Classification needs 2–${LIMITS.maxOutputs} classes.`;
  for (let i = 0; i < d.x.length; i++) {
    const r = d.x[i];
    if (!Array.isArray(r) || r.length !== d.featureNames.length || !r.every(Number.isFinite)) return `Row ${i + 1} has missing or non-numeric features.`;
    const y = d.y[i];
    if (!Number.isFinite(y)) return `Row ${i + 1} has a non-numeric label.`;
    if (d.task === 'classification' && (!Number.isInteger(y) || y < 0 || y >= d.classNames.length)) return `Row ${i + 1} has an unknown class.`;
  }
  return null;
}

export function fitScaler(rows: number[][], kind: PrepConfig['normalize'], dims: number): Scaler {
  const offset = new Array(dims).fill(0), scale = new Array(dims).fill(1);
  if (kind === 'none' || !rows.length) return { offset, scale };
  for (let j = 0; j < dims; j++) {
    if (kind === 'standard') {
      let m = 0, v = 0;
      for (const r of rows) m += r[j] / rows.length;
      for (const r of rows) v += (r[j] - m) ** 2 / rows.length;
      offset[j] = m; scale[j] = Math.sqrt(v) || 1;
    } else {
      let lo = Infinity, hi = -Infinity;
      for (const r of rows) { lo = Math.min(lo, r[j]); hi = Math.max(hi, r[j]); }
      offset[j] = lo; scale[j] = hi - lo || 1;
    }
  }
  return { offset, scale };
}

export const applyScaler = (s: Scaler, r: ArrayLike<number>): number[] => Array.from({ length: r.length }, (_, j) => (r[j] - s.offset[j]) / s.scale[j]);
export const invertScaler = (s: Scaler, r: ArrayLike<number>): number[] => Array.from({ length: r.length }, (_, j) => r[j] * s.scale[j] + s.offset[j]);

/** Number of output units the targets need for a given loss. */
export function targetWidth(d: Dataset, outputUnits: number): number {
  if (d.task === 'regression') return 1;
  return d.classNames.length === 2 && outputUnits === 1 ? 1 : d.classNames.length;
}

export function encodeTarget(d: Dataset, label: number, width: number, yScaler: Scaler): number[] {
  if (d.task === 'regression') return applyScaler(yScaler, [label]);
  if (width === 1) return [label];
  return Array.from({ length: width }, (_, k) => (k === label ? 1 : 0));
}

/**
 * Shuffles (seeded), splits into train/val/test and normalises.
 * Scalers are fitted on the training rows only, so no information leaks from held-out data.
 */
export function prepare(d: Dataset, cfg: PrepConfig, outputUnits: number): Prepared {
  const err = validateDataset(d);
  if (err) throw new Error(err);
  const n = d.x.length;
  if (n < 2) throw new Error('Add at least 2 data points.');
  const { valFraction: vf, testFraction: tf } = cfg;
  if (!(vf >= 0 && tf >= 0 && vf + tf < 1)) throw new Error('Validation + test fractions must be below 100%.');
  const order = new RNG(cfg.seed).permutation(n);
  const nVal = Math.floor(n * vf), nTest = Math.floor(n * tf);
  const val = order.slice(0, nVal), test = order.slice(nVal, nVal + nTest), train = order.slice(nVal + nTest);
  const xScaler = fitScaler(train.map(i => d.x[i]), cfg.normalize, d.featureNames.length);
  const yScaler = d.task === 'regression' && cfg.normalizeTarget
    ? fitScaler(train.map(i => [d.y[i]]), 'standard', 1)
    : { offset: [0], scale: [1] };
  const width = targetWidth(d, outputUnits);
  const build = (idx: number[]): Split => {
    const cols = d.featureNames.length;
    const x: Matrix = { data: new Float64Array(idx.length * cols), rows: idx.length, cols };
    const y: Matrix = { data: new Float64Array(idx.length * width), rows: idx.length, cols: width };
    idx.forEach((i, r) => { x.data.set(applyScaler(xScaler, d.x[i]), r * cols); y.data.set(encodeTarget(d, d.y[i], width, yScaler), r * width); });
    return { x, y };
  };
  return { train: build(train), val: build(val), test: build(test), xScaler, yScaler, indices: { train, val, test }, outputSize: width };
}
