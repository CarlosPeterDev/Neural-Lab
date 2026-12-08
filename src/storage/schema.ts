/** Experiment records plus strict validation of everything that can be imported. */
import { Network, validateSpec } from '../core/network';
import { validateConfig, type EpochRecord, type Metrics } from '../core/trainer';
import { DEFAULT_CONFIG, type NetworkState, type TrainConfig } from '../core/types';
import { validateDataset } from '../data/prepare';
import { DEFAULT_PREP, type Dataset, type PrepConfig } from '../data/types';
import type { AdvConfig, AdvPoint } from '../adv/session';

export interface Run {
  id: string; createdAt: number; status: 'done' | 'stopped' | 'partial';
  config: TrainConfig; prep: PrepConfig; spec: NetworkState['spec'];
  datasetName: string; history: EpochRecord[]; test: Metrics | null; elapsedMs: number;
  finalState: NetworkState;
}
export interface Experiment {
  id: string; name: string; createdAt: number; updatedAt: number; notes: string;
  network: NetworkState; config: TrainConfig; prep: PrepConfig; dataset: Dataset; runs: Run[];
}
export interface AdvRun {
  id: string; createdAt: number; name: string; config: AdvConfig; history: AdvPoint[]; paramCount: number;
  weights: { name: string; rows: number; cols: number; data: number[] }[] | null;
}

export const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

export const FILE_KINDS = { model: 'nnlab.model', dataset: 'nnlab.dataset', experiment: 'nnlab.experiment' } as const;

function parseJSON(text: string, kind: string): Record<string, unknown> {
  if (text.length > 30_000_000) throw new Error('File is too large (limit 30 MB).');
  let v: unknown;
  try { v = JSON.parse(text); } catch { throw new Error('File is not valid JSON.'); }
  if (!v || typeof v !== 'object' || (v as { kind?: string }).kind !== kind) throw new Error(`File is not a ${kind} export.`);
  return v as Record<string, unknown>;
}

function checkState(s: unknown): NetworkState {
  const st = s as NetworkState;
  if (!st || typeof st !== 'object' || !st.spec) throw new Error('Network definition is missing.');
  const err = validateSpec(st.spec);
  if (err) throw new Error(err);
  return Network.fromState(st).toState();
}
function checkConfig(c: unknown): TrainConfig {
  const cfg = { ...DEFAULT_CONFIG, ...(c as object) } as TrainConfig;
  const err = validateConfig(cfg);
  if (err) throw new Error(err);
  return cfg;
}
function checkData(d: unknown): Dataset {
  const err = validateDataset(d as Dataset);
  if (err) throw new Error(err);
  return d as Dataset;
}

export const exportModel = (network: NetworkState, config: TrainConfig) => JSON.stringify({ kind: FILE_KINDS.model, version: 1, network, config });
export function importModel(text: string): { network: NetworkState; config: TrainConfig } {
  const v = parseJSON(text, FILE_KINDS.model);
  return { network: checkState(v.network), config: checkConfig(v.config) };
}
export const exportDataset = (dataset: Dataset) => JSON.stringify({ kind: FILE_KINDS.dataset, version: 1, dataset });
export const importDataset = (text: string): Dataset => checkData(parseJSON(text, FILE_KINDS.dataset).dataset);

export const exportExperiment = (experiment: Experiment) => JSON.stringify({ kind: FILE_KINDS.experiment, version: 1, experiment });
export function importExperiment(text: string): Experiment {
  const e = parseJSON(text, FILE_KINDS.experiment).experiment as Experiment;
  if (!e || typeof e.name !== 'string' || !Array.isArray(e.runs)) throw new Error('Experiment is incomplete.');
  const runs = e.runs.map(r => {
    if (!r || !Array.isArray(r.history) || !r.history.every(h => Number.isFinite(h.epoch) && Number.isFinite(h.trainLoss) && Array.isArray(h.layers))) throw new Error('A training run in the file is malformed.');
    const finalState = checkState(r.finalState);
    return { ...r, id: String(r.id), config: checkConfig(r.config), prep: { ...DEFAULT_PREP, ...r.prep }, spec: finalState.spec, finalState };
  });
  return {
    id: newId(), name: e.name.slice(0, 120), notes: String(e.notes ?? ''), createdAt: Number(e.createdAt) || Date.now(), updatedAt: Date.now(),
    network: checkState(e.network), config: checkConfig(e.config), prep: { ...DEFAULT_PREP, ...e.prep }, dataset: checkData(e.dataset), runs,
  };
}

export function historyToCSV(run: Run): string {
  const nl = run.spec.layers.length;
  const head = ['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'learning_rate',
    ...Array.from({ length: nl }, (_, i) => `grad_norm_L${i + 1}`), ...Array.from({ length: nl }, (_, i) => `param_change_L${i + 1}`)];
  const lines = run.history.map(h => [h.epoch, h.trainLoss, h.valLoss ?? '', h.trainAcc ?? '', h.valAcc ?? '', h.lr,
    ...h.layers.map(l => l.gradNorm), ...h.layers.map(l => l.deltaNorm)].join(','));
  return [head.join(','), ...lines].join('\n') + '\n';
}
