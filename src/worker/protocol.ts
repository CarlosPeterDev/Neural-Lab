import type { BatchResult, EpochRecord, Metrics } from '../core/trainer';
import type { NetworkState, TrainConfig } from '../core/types';
import type { Boundary } from '../data/boundary';
import type { Dataset, PrepConfig } from '../data/types';
import type { AdvConfig, AdvExample, AdvPoint } from '../adv/session';

export interface TrainJob { state: NetworkState; config: TrainConfig; dataset: Dataset; prep: PrepConfig; boundaryRes: number; snapshotMs: number; }

export type ToWorker =
  | { type: 'init'; runId: number; job: TrainJob }
  | { type: 'run' }
  | { type: 'pause' }
  | { type: 'step'; unit: 'batch' | 'epoch' }
  | { type: 'stop' };

export interface Snapshot {
  runId: number;
  status: 'ready' | 'running' | 'paused' | 'done' | 'stopped';
  epoch: number; batch: number; batchesPerEpoch: number;
  state: NetworkState;
  /** Gradients of the most recent mini-batch. */
  gradW: number[][]; gradB: number[][];
  batchLoss: BatchResult['batchLoss'] | null;
  newRecords: EpochRecord[];
  boundary: Boundary | null;
  elapsedMs: number;
  test: Metrics | null;
}
export type FromWorker = { type: 'snapshot'; snapshot: Snapshot } | { type: 'error'; runId: number; message: string };

export type ToAdvWorker =
  | { type: 'init'; runId: number; config: AdvConfig }
  | { type: 'run' } | { type: 'pause' } | { type: 'step' } | { type: 'stop' }
  | { type: 'example'; index: number };
export type FromAdvWorker =
  | { type: 'progress'; runId: number; status: 'ready' | 'running' | 'paused' | 'done' | 'stopped'; step: number; paramCount: number; points: AdvPoint[]; example: AdvExample; weights: { name: string; rows: number; cols: number; data: number[] }[] | null }
  | { type: 'error'; runId: number; message: string };
