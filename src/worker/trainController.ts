/** Transport-independent training loop, so it can be unit-tested without a real Worker. */
import { Network } from '../core/network';
import { evaluate, TrainingSession } from '../core/trainer';
import { computeBoundary } from '../data/boundary';
import { prepare, type Prepared } from '../data/prepare';
import type { FromWorker, Snapshot, ToWorker, TrainJob } from './protocol';

export function createTrainController(post: (m: FromWorker) => void, schedule: (fn: () => void) => void, now: () => number = () => performance.now()) {
  let session: TrainingSession | null = null;
  let job: TrainJob | null = null;
  let prepared: Prepared | null = null;
  let runId = 0;
  let status: Snapshot['status'] = 'ready';
  let sent = 0, lastPost = 0, elapsed = 0, token = 0;
  let batchLoss: number | null = null;

  function emit() {
    if (!session || !job || !prepared) return;
    const net = session.net;
    const finished = status === 'done' || status === 'stopped';
    post({
      type: 'snapshot',
      snapshot: {
        runId, status, epoch: session.epoch, batch: session.batchIndex, batchesPerEpoch: session.batchesPerEpoch,
        state: net.toState(),
        gradW: net.layers.map(l => Array.from(l.gW)), gradB: net.layers.map(l => Array.from(l.gb)),
        batchLoss,
        newRecords: session.history.slice(sent),
        // evaluating on a copy keeps the live gradient/activation buffers untouched
        boundary: job.boundaryRes > 0 ? computeBoundary(Network.fromState(net.toState()), job.dataset, prepared.xScaler, prepared.yScaler, job.boundaryRes) : null,
        elapsedMs: elapsed,
        test: finished && prepared.test.x.rows ? evaluate(Network.fromState(net.toState()), prepared.test, job.config.loss, job.dataset.task) : null,
      },
    });
    sent = session.history.length;
    lastPost = now();
  }

  function fail(e: unknown) {
    status = 'stopped'; token++; session = null;
    post({ type: 'error', runId, message: e instanceof Error ? e.message : String(e) });
  }

  function loop(my: number) {
    if (my !== token || status !== 'running' || !session) return;
    try {
      const t0 = now();
      // work in ~30 ms slices so pause/stop messages are handled promptly
      while (!session.done && now() - t0 < 30) batchLoss = session.trainBatch().batchLoss;
      elapsed += now() - t0;
      if (session.done) { status = 'done'; emit(); return; }
      if (now() - lastPost >= (job?.snapshotMs ?? 100)) emit();
      schedule(() => loop(my));
    } catch (e) { fail(e); }
  }

  return function handle(msg: ToWorker) {
    try {
      if (msg.type === 'init') {
        token++; runId = msg.runId; job = msg.job; session = null; sent = 0; elapsed = 0; batchLoss = null;
        const net = Network.fromState(job.state);
        prepared = prepare(job.dataset, job.prep, net.outputSize);
        session = new TrainingSession(net, job.config, prepared.train, prepared.val, job.dataset.task);
        status = 'ready'; emit();
        return;
      }
      if (!session) return;
      if (msg.type === 'run') {
        if (session.done || status === 'running' || status === 'stopped') return;
        status = 'running'; const my = ++token; emit(); schedule(() => loop(my));
      } else if (msg.type === 'pause') {
        if (status !== 'running') return;
        status = 'paused'; token++; emit();
      } else if (msg.type === 'step') {
        if (session.done || status === 'running' || status === 'stopped') return;
        const t0 = now();
        if (msg.unit === 'batch') batchLoss = session.trainBatch().batchLoss;
        else { for (;;) { const r = session.trainBatch(); batchLoss = r.batchLoss; if (r.epochRecord) break; } }
        elapsed += now() - t0;
        status = session.done ? 'done' : 'paused'; emit();
      } else if (msg.type === 'stop') {
        if (status === 'done' || status === 'stopped') return;
        status = 'stopped'; token++; emit();
      }
    } catch (e) { fail(e); }
  };
}
