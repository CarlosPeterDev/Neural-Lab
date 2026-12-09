import { useSyncExternalStore } from 'react';

export interface Progress { step: number; done: Record<string, boolean>; completed: boolean; }
interface LearnState {
  tour: { steps: TourStep[]; index: number } | null;
  explain: boolean;
  welcome: boolean;
  lesson: string | null;
  minimised: boolean;
  progress: Record<string, Progress>;
}
export interface TourStep { route: string; pageName: string; entry: import('./help').HelpEntry; }

const read = <T,>(key: string, fallback: T): T => { try { const v = localStorage.getItem(key); return v ? (JSON.parse(v) as T) : fallback; } catch { return fallback; } };
const write = (key: string, v: unknown) => { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* storage blocked */ } };

let state: LearnState = {
  tour: null, explain: false, welcome: !read('nnlab.welcomed', false),
  lesson: read<string | null>('nnlab.lesson', null), minimised: false,
  progress: read<Record<string, Progress>>('nnlab.progress', {}),
};
const listeners = new Set<() => void>();
function set(p: Partial<LearnState>) {
  state = { ...state, ...p };
  if ('progress' in p) write('nnlab.progress', state.progress);
  if ('lesson' in p) write('nnlab.lesson', state.lesson);
  listeners.forEach(l => l());
}
export const useLearn = () => useSyncExternalStore(l => { listeners.add(l); return () => listeners.delete(l); }, () => state);
export const getLearn = () => state;

export function dismissWelcome() { write('nnlab.welcomed', true); set({ welcome: false }); }
export function startTour(steps: TourStep[]) { dismissWelcome(); set({ tour: { steps, index: 0 }, explain: false, minimised: true }); }
export function tourGo(index: number) { if (state.tour) set({ tour: { ...state.tour, index: Math.max(0, Math.min(state.tour.steps.length - 1, index)) } }); }
export function endTour() { set({ tour: null }); }
export function setExplain(explain: boolean) { dismissWelcome(); set({ explain, tour: null }); }

export const progressOf = (id: string): Progress => state.progress[id] ?? { step: 0, done: {}, completed: false };
const update = (id: string, p: Partial<Progress>) => set({ progress: { ...state.progress, [id]: { ...progressOf(id), ...p } } });
export function openLesson(id: string) { dismissWelcome(); set({ lesson: id, minimised: false }); }
export function closeLesson() { set({ lesson: null }); }
export function minimise(minimised: boolean) { set({ minimised }); }
export function setStep(id: string, step: number) { update(id, { step }); }
export function markDone(id: string, key: string) { if (!progressOf(id).done[key]) update(id, { done: { ...progressOf(id).done, [key]: true } }); }
export function complete(id: string) { update(id, { completed: true }); }
export function restartLesson(id: string) { update(id, { step: 0, done: {}, completed: false }); }

/** Things a lesson can ask the learner to do that are not visible in the app state. */
const flags = new Set<string>();
export function setFlag(f: string) { if (!flags.has(f)) { flags.add(f); set({}); } }
export const hasFlag = (f: string) => flags.has(f);
export function clearFlags() { flags.clear(); }
