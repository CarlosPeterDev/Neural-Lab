import { useSyncExternalStore } from 'react';
import type { EpochRecord, Metrics } from '../core/trainer';
import { DEFAULT_CONFIG, type NetworkSpec, type NetworkState, type TrainConfig } from '../core/types';
import { generate, type GeneratorId } from '../data/generators';
import { prepare, validateDataset } from '../data/prepare';
import { DEFAULT_PREP, type Dataset, type PrepConfig } from '../data/types';
import type { Snapshot, ToWorker, FromWorker, TrainJob } from '../worker/protocol';
import * as db from '../storage/db';
import { newId, type Experiment, type Run } from '../storage/schema';
import { compatibility, fitSpec, reshapeState } from './model';
import { applyTheme, loadSettings, profileFor, saveSettings, type Settings } from './settings';

export type Status = 'idle' | Snapshot['status'] | 'starting';

export interface AppState {
  loaded: boolean;
  settings: Settings;
  name: string;
  experimentId: string | null;
  dirty: boolean;
  network: NetworkState;
  config: TrainConfig;
  prep: PrepConfig;
  dataset: Dataset;
  runs: Run[];
  experiments: Experiment[];
  // live training
  status: Status;
  history: EpochRecord[];
  snapshot: Snapshot | null;
  test: Metrics | null;
  error: string | null;
  notice: string | null;
}

const initialData = generate('moons', { samples: 300, noise: 0.15, seed: 1 });
const initialSpec: NetworkSpec = { inputSize: 2, init: 'auto', layers: [{ units: 8, activation: 'tanh' }, { units: 8, activation: 'tanh' }, { units: 1, activation: 'sigmoid' }] };

let state: AppState = {
  loaded: false, settings: loadSettings(), name: 'Untitled experiment', experimentId: null, dirty: false,
  network: reshapeState(null, initialSpec, DEFAULT_CONFIG.seed), config: DEFAULT_CONFIG, prep: DEFAULT_PREP, dataset: initialData,
  runs: [], experiments: [], status: 'idle', history: [], snapshot: null, test: null, error: null, notice: null,
};

const listeners = new Set<() => void>();
function set(patch: Partial<AppState>) {
  state = { ...state, ...patch };
  listeners.forEach(l => l());
}
export const getState = () => state;
export function useApp(): AppState {
  return useSyncExternalStore(l => { listeners.add(l); return () => listeners.delete(l); }, getState);
}

const msg = (e: unknown) => (e instanceof Error ? e.message : String(e));
export const showError = (e: unknown) => set({ error: msg(e) });
export const clearError = () => set({ error: null });
export const notify = (notice: string | null) => set({ notice });

// ---------------- persistence of the open workspace ----------------
const WORKSPACE_KEYS = ['name', 'experimentId', 'dirty', 'network', 'config', 'prep', 'dataset', 'runs'] as const;
let saveTimer: ReturnType<typeof setTimeout> | undefined;
function persist() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    const snap = Object.fromEntries(WORKSPACE_KEYS.map(k => [k, state[k]]));
    db.put('kv', 'workspace', snap).catch(e => showError(`Could not save the workspace: ${msg(e)}`));
  }, 300);
}
function change(patch: Partial<AppState>) { set({ dirty: true, ...patch }); persist(); }

export async function init() {
  applyTheme(state.settings.theme);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { applyTheme(state.settings.theme); set({}); });
  try {
    const [ws, experiments] = await Promise.all([db.get<Partial<AppState>>('kv', 'workspace'), db.all<Experiment>('experiments')]);
    const valid = ws && ws.dataset && !validateDataset(ws.dataset) && ws.network;
    set({ ...(valid ? ws : {}), experiments: sortExp(experiments), loaded: true });
    if (!db.persistent) set({ notice: 'Browser storage is unavailable: experiments will be lost when you close this tab.' });
  } catch (e) {
    set({ loaded: true, error: `Could not read saved data: ${msg(e)}` });
  }
}

export function updateSettings(patch: Partial<Settings>) {
  const settings = { ...state.settings, ...patch };
  saveSettings(settings); applyTheme(settings.theme); set({ settings });
}

// ---------------- training worker ----------------
let worker: Worker | null = null;
let runId = 0;
let runMeta: { id: string; job: TrainJob } | null = null;

function killWorker() { worker?.terminate(); worker = null; runMeta = null; runId++; }

export const isBusy = () => state.status === 'running' || state.status === 'starting';
export const hasSession = () => ['starting', 'ready', 'running', 'paused'].includes(state.status);

function recordRun(status: Run['status']) {
  if (!runMeta || !state.history.length || !state.snapshot) return;
  const { job, id } = runMeta;
  const run: Run = {
    id, createdAt: Date.now(), status, config: job.config, prep: job.prep, spec: job.state.spec, datasetName: job.dataset.name,
    history: state.history, test: state.snapshot.test, elapsedMs: state.snapshot.elapsedMs, finalState: state.snapshot.state,
  };
  change({ runs: [run, ...state.runs.filter(r => r.id !== id)].slice(0, 20) });
}

function onWorkerMessage(m: FromWorker) {
  if (m.type === 'error') {
    if (m.runId !== runId) return;
    killWorker();
    set({ status: 'idle', error: m.message });
    return;
  }
  const s = m.snapshot;
  if (s.runId !== runId) return;
  const history = s.newRecords.length ? [...state.history, ...s.newRecords] : state.history;
  set({ status: s.status, snapshot: s, history, network: s.state, test: s.test ?? state.test });
  if (s.status === 'done' || s.status === 'stopped') { recordRun(s.status); killWorker(); persist(); }
  else if (s.status === 'paused') change({});
}

function ensureSession(): boolean {
  if (worker && hasSession()) return true;
  const { network, dataset, config, prep, settings } = state;
  const problem = compatibility(network, dataset, config.loss);
  if (problem) { set({ error: problem }); return false; }
  killWorker();
  const profile = profileFor(settings.quality);
  const job: TrainJob = { state: network, config, dataset, prep, boundaryRes: profile.boundaryRes, snapshotMs: profile.snapshotMs };
  try {
    worker = new Worker(new URL('../worker/train.worker.ts', import.meta.url), { type: 'module' });
  } catch (e) { showError(`Could not start the training worker: ${msg(e)}`); return false; }
  worker.onmessage = (e: MessageEvent<FromWorker>) => onWorkerMessage(e.data);
  worker.onerror = e => { killWorker(); set({ status: 'idle', error: `Training worker crashed: ${e.message}` }); };
  runMeta = { id: newId(), job };
  set({ status: 'starting', history: [], snapshot: null, test: null, error: null });
  send({ type: 'init', runId, job });
  return true;
}
const send = (m: ToWorker) => worker?.postMessage(m);

export function startTraining() { if (ensureSession()) send({ type: 'run' }); }
export function pauseTraining() { send({ type: 'pause' }); }
export function stepTraining(unit: 'batch' | 'epoch') { if (ensureSession()) send({ type: 'step', unit }); }
export function stopTraining() { send({ type: 'stop' }); }
/** Discards the current session and re-initialises all parameters from the seed. */
export function resetTraining() {
  killWorker();
  try {
    const fresh = new Map(state.network.masks.map((m, i) => [i, m]));
    const network = reshapeState(null, state.network.spec, state.config.seed);
    network.masks = network.masks.map((m, i) => fresh.get(i) ?? m);
    network.weights = network.weights.map((w, i) => w.map((v, k) => v * network.masks[i][k]));
    change({ network, status: 'idle', history: [], snapshot: null, test: null, error: null });
  } catch (e) { showError(e); }
}
/** Any structural or data change ends the live session; progress so far is kept as a run. */
function endSession() {
  if (hasSession()) { recordRun('partial'); killWorker(); }
  set({ status: 'idle', snapshot: null, history: [], test: null });
}

// ---------------- editing ----------------
export function setConfig(patch: Partial<TrainConfig>) { endSession(); change({ config: { ...state.config, ...patch }, error: null }); }
export function setPrep(patch: Partial<PrepConfig>) { endSession(); change({ prep: { ...state.prep, ...patch }, error: null }); }

export function setSpec(spec: NetworkSpec) {
  try {
    const network = reshapeState(state.network, spec, state.config.seed);
    endSession(); change({ network, error: null });
  } catch (e) { showError(e); }
}
export function setNetwork(network: NetworkState) { endSession(); change({ network, error: null }); }

export function setParameter(kind: 'weight' | 'bias' | 'mask', layer: number, index: number, value: number) {
  if (!Number.isFinite(value)) return;
  const n = state.network;
  const copy: NetworkState = { spec: n.spec, weights: n.weights.map(a => a.slice()), biases: n.biases.map(a => a.slice()), masks: n.masks.map(a => a.slice()) };
  if (kind === 'weight') copy.weights[layer][index] = value * copy.masks[layer][index];
  else if (kind === 'bias') copy.biases[layer][index] = value;
  else { copy.masks[layer][index] = value ? 1 : 0; if (!value) copy.weights[layer][index] = 0; }
  endSession(); change({ network: copy });
}

export function setDataset(dataset: Dataset, refit = true) {
  const err = validateDataset(dataset);
  if (err) { set({ error: err }); return; }
  endSession();
  const patch: Partial<AppState> = { dataset, error: null };
  if (refit && compatibility(state.network, dataset, state.config.loss) && dataset.x.length >= 2) {
    try {
      const { spec, loss } = fitSpec(state.network.spec, dataset);
      patch.network = reshapeState(state.network, spec, state.config.seed);
      patch.config = { ...state.config, loss };
      patch.notice = 'Input/output layers and loss were adjusted to match the dataset.';
    } catch (e) { patch.error = msg(e); }
  }
  change(patch);
}
export function fitToDataset() {
  try {
    const { spec, loss } = fitSpec(state.network.spec, state.dataset);
    endSession(); change({ network: reshapeState(state.network, spec, state.config.seed), config: { ...state.config, loss }, error: null });
  } catch (e) { showError(e); }
}
export function loadGenerator(id: GeneratorId, samples = 300, noise = 0.1, seed = 1, classes = 3) {
  try { setDataset(generate(id, { samples, noise, seed, classes })); } catch (e) { showError(e); }
}
export function rename(name: string) { change({ name }); }

export function prepared() {
  try { return prepare(state.dataset, state.prep, state.network.spec.layers[state.network.spec.layers.length - 1].units); }
  catch { return null; }
}

// ---------------- experiments ----------------
const mayDiscard = () => !state.dirty || confirm('Discard unsaved changes in the current experiment?');
const sortExp = (e: Experiment[]) => [...e].sort((a, b) => b.updatedAt - a.updatedAt);
async function refresh() { set({ experiments: sortExp(await db.all<Experiment>('experiments')) }); }

export async function saveExperiment(asNew = false) {
  try {
    const existing = asNew ? undefined : state.experiments.find(e => e.id === state.experimentId);
    const e: Experiment = {
      id: existing?.id ?? newId(), name: state.name.trim() || 'Untitled experiment', notes: existing?.notes ?? '',
      createdAt: existing?.createdAt ?? Date.now(), updatedAt: Date.now(),
      network: state.network, config: state.config, prep: state.prep, dataset: state.dataset, runs: state.runs,
    };
    await db.put('experiments', e.id, e);
    await refresh();
    set({ experimentId: e.id, dirty: false, notice: db.persistent ? `Saved “${e.name}”.` : 'Saved for this tab only (storage unavailable).' });
    persist();
  } catch (e) { showError(`Save failed: ${msg(e)}`); }
}
export function openExperiment(id: string) {
  const e = state.experiments.find(x => x.id === id);
  if (!e || !mayDiscard()) return;
  endSession();
  set({ experimentId: e.id, name: e.name, network: e.network, config: e.config, prep: e.prep, dataset: e.dataset, runs: e.runs, dirty: false, error: null, history: e.runs[0]?.history ?? [], test: e.runs[0]?.test ?? null, notice: `Opened “${e.name}”.` });
  persist();
}
export async function duplicateExperiment(id: string) {
  const e = state.experiments.find(x => x.id === id);
  if (!e) return;
  const copy: Experiment = { ...structuredClone(e), id: newId(), name: `${e.name} (copy)`, createdAt: Date.now(), updatedAt: Date.now() };
  try { await db.put('experiments', copy.id, copy); await refresh(); } catch (err) { showError(err); }
}
export async function addExperiment(e: Experiment) {
  try { await db.put('experiments', e.id, e); await refresh(); notify(`Imported “${e.name}”.`); } catch (err) { showError(err); }
}
export async function deleteExperiment(id: string) {
  try {
    await db.remove('experiments', id); await refresh();
    if (state.experimentId === id) change({ experimentId: null });
  } catch (e) { showError(e); }
}
export function newWorkspace() {
  if (!mayDiscard()) return;
  endSession();
  change({ name: 'Untitled experiment', experimentId: null, runs: [], network: reshapeState(null, initialSpec, DEFAULT_CONFIG.seed), config: DEFAULT_CONFIG, prep: DEFAULT_PREP, dataset: initialData, error: null });
}
/** Replaces the workspace with a prepared experiment (used by lessons). Returns false if cancelled. */
export function loadWorkspace(name: string, ws: Pick<AppState, 'network' | 'dataset' | 'config' | 'prep'>): boolean {
  if (!mayDiscard()) return false;
  endSession();
  // dirty stays false: moving between lesson steps should not ask about discarding the untouched setup
  set({ ...ws, name, experimentId: null, runs: [], dirty: false, error: null });
  persist();
  return true;
}
export function addRuns(runs: Run[]) { change({ runs: [...runs, ...state.runs].slice(0, 20) }); }
export function deleteRun(id: string) { change({ runs: state.runs.filter(r => r.id !== id) }); }
/** Loads the network, configuration and curves of a previous run. */
export function restoreRun(run: Run) {
  endSession();
  change({ network: run.finalState, config: run.config, prep: run.prep, history: run.history, test: run.test, notice: 'Restored the model and settings from that run.' });
}
export async function eraseEverything() {
  killWorker();
  clearTimeout(saveTimer);
  await db.clearAll();
  location.reload();
}
