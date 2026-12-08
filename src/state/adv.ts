/** Controller for the advanced-architecture worker. Lives outside React so training survives navigation. */
import { useSyncExternalStore } from 'react';
import { defaultAdvConfig, type AdvConfig, type AdvExample, type AdvPoint } from '../adv/session';
import * as db from '../storage/db';
import { newId, type AdvRun } from '../storage/schema';
import type { FromAdvWorker, ToAdvWorker } from '../worker/protocol';
import { notify, showError } from './store';

interface AdvState {
  config: AdvConfig; status: 'idle' | 'starting' | 'ready' | 'running' | 'paused' | 'done' | 'stopped';
  step: number; paramCount: number; history: AdvPoint[]; example: AdvExample | null; exampleIndex: number;
  weights: AdvRun['weights']; runs: AdvRun[];
}
let state: AdvState = { config: defaultAdvConfig('cnn'), status: 'idle', step: 0, paramCount: 0, history: [], example: null, exampleIndex: 0, weights: null, runs: [] };
const listeners = new Set<() => void>();
const set = (p: Partial<AdvState>) => { state = { ...state, ...p }; listeners.forEach(l => l()); };
export const useAdv = () => useSyncExternalStore(l => { listeners.add(l); return () => listeners.delete(l); }, () => state);

let worker: Worker | null = null, runId = 0;
const send = (m: ToAdvWorker) => worker?.postMessage(m);

export async function loadAdvRuns() {
  try { set({ runs: (await db.all<AdvRun>('advRuns')).sort((a, b) => b.createdAt - a.createdAt) }); } catch (e) { showError(e); }
}
export function setAdvConfig(config: AdvConfig) {
  worker?.terminate(); worker = null; runId++;
  set({ config, status: 'idle', step: 0, paramCount: 0, history: [], example: null, exampleIndex: 0, weights: null });
}
function ensure() {
  if (worker && state.status !== 'done' && state.status !== 'stopped') return;
  worker?.terminate();
  worker = new Worker(new URL('../worker/adv.worker.ts', import.meta.url), { type: 'module' });
  const id = ++runId;
  worker.onmessage = ({ data }: MessageEvent<FromAdvWorker>) => {
    if (data.runId !== runId) return;
    if (data.type === 'error') { setAdvConfig(state.config); showError(data.message); return; }
    set({ status: data.status, step: data.step, paramCount: data.paramCount, history: [...state.history, ...data.points], example: data.example, weights: data.weights ?? state.weights });
  };
  worker.onerror = e => { setAdvConfig(state.config); showError(`Training worker crashed: ${e.message}`); };
  set({ status: 'starting', history: [], step: 0, weights: null, exampleIndex: 0 });
  send({ type: 'init', runId: id, config: state.config });
}
export const advStart = () => { ensure(); send({ type: 'run' }); };
export const advPause = () => send({ type: 'pause' });
export const advStep = () => { ensure(); send({ type: 'step' }); };
export const advStop = () => send({ type: 'stop' });
export const advReset = () => setAdvConfig(state.config);
export function advExample(index: number) { set({ exampleIndex: index }); send({ type: 'example', index }); }
export async function saveAdvRun(name: string) {
  if (!state.history.length) return;
  const run: AdvRun = { id: newId(), createdAt: Date.now(), name, config: state.config, history: state.history, paramCount: state.paramCount, weights: state.weights };
  try { await db.put('advRuns', run.id, run); await loadAdvRuns(); notify(`Saved “${name}”. Compare it in Experiments.`); } catch (e) { showError(e); }
}
export async function deleteAdvRun(id: string) {
  try { await db.remove('advRuns', id); await loadAdvRuns(); } catch (e) { showError(e); }
}
