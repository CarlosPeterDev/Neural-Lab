import { AdvSession } from '../adv/session';
import type { FromAdvWorker, ToAdvWorker } from './protocol';

const ctx = self as unknown as { postMessage(m: FromAdvWorker): void; onmessage: ((e: MessageEvent<ToAdvWorker>) => void) | null };
type Status = 'ready' | 'running' | 'paused' | 'done' | 'stopped';
let s: AdvSession | null = null, status: Status = 'ready', runId = 0, token = 0, sent = 0, last = 0, exampleIndex = 0;

function emit() {
  if (!s) return;
  const final = status !== 'ready' && status !== 'running';
  ctx.postMessage({
    type: 'progress', runId, status, step: s.step, paramCount: s.paramCount,
    points: s.history.slice(sent), example: s.example(exampleIndex),
    weights: final ? s.model.params.map((p, i) => ({ name: s!.model.names[i], rows: p.rows, cols: p.cols, data: Array.from(p.data) })) : null,
  });
  sent = s.history.length;
  last = performance.now();
}
function fail(e: unknown) {
  token++; s = null;
  ctx.postMessage({ type: 'error', runId, message: e instanceof Error ? e.message : String(e) });
}
function loop(my: number) {
  if (my !== token || status !== 'running' || !s) return;
  try {
    const t0 = performance.now();
    do s.trainStep(); while (!s.done && performance.now() - t0 < 30);
    if (s.done) { status = 'done'; emit(); return; }
    if (performance.now() - last > 250) emit();
    setTimeout(() => loop(my), 0);
  } catch (e) { fail(e); }
}
ctx.onmessage = ({ data: m }) => {
  try {
    if (m.type === 'init') { token++; runId = m.runId; sent = 0; exampleIndex = 0; s = null; s = new AdvSession(m.config); status = 'ready'; emit(); return; }
    if (!s) return;
    if (m.type === 'run') { if (s.done || status === 'running' || status === 'stopped') return; status = 'running'; const my = ++token; emit(); setTimeout(() => loop(my), 0); }
    else if (m.type === 'pause') { if (status === 'running') { status = 'paused'; token++; emit(); } }
    else if (m.type === 'step') { if (s.done || status === 'running' || status === 'stopped') return; s.trainStep(); status = s.done ? 'done' : 'paused'; emit(); }
    else if (m.type === 'stop') { if (status !== 'done' && status !== 'stopped') { status = 'stopped'; token++; emit(); } }
    else if (m.type === 'example') { exampleIndex = m.index; if (status !== 'running') emit(); }
  } catch (e) { fail(e); }
};
