/** Trains one variant to completion in its own worker (used by the comparison sweeps). */
import type { FromWorker, ToWorker, TrainJob } from '../worker/protocol';
import { newId, type Run } from '../storage/schema';
import type { EpochRecord } from '../core/trainer';

export function runJob(job: TrainJob, onProgress: (epoch: number) => void, signal: AbortSignal): Promise<Run> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('../worker/train.worker.ts', import.meta.url), { type: 'module' });
    const history: EpochRecord[] = [];
    const finish = (fn: () => void) => { worker.terminate(); signal.removeEventListener('abort', abort); fn(); };
    const abort = () => finish(() => reject(new Error('Sweep cancelled.')));
    if (signal.aborted) return abort();
    signal.addEventListener('abort', abort);
    worker.onerror = e => finish(() => reject(new Error(e.message)));
    worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
      if (data.type === 'error') return finish(() => reject(new Error(data.message)));
      const s = data.snapshot;
      history.push(...s.newRecords);
      onProgress(s.epoch);
      if (s.status === 'done') finish(() => resolve({
        id: newId(), createdAt: Date.now(), status: 'done', config: job.config, prep: job.prep, spec: job.state.spec,
        datasetName: job.dataset.name, history, test: s.test, elapsedMs: s.elapsedMs, finalState: s.state,
      }));
    };
    const send = (m: ToWorker) => worker.postMessage(m);
    send({ type: 'init', runId: 1, job: { ...job, boundaryRes: 0, snapshotMs: 250 } });
    send({ type: 'run' });
  });
}
