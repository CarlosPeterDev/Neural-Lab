import type { FromWorker, ToWorker } from './protocol';
import { createTrainController } from './trainController';

const ctx = self as unknown as { postMessage(m: FromWorker): void; onmessage: ((e: MessageEvent<ToWorker>) => void) | null };
const handle = createTrainController(m => ctx.postMessage(m), fn => setTimeout(fn, 0));
ctx.onmessage = e => handle(e.data);
