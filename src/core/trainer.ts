import { sampleLoss, validateLossPairing } from './losses';
import { Network } from './network';
import { Optimizer } from './optimizers';
import { RNG } from './rng';
import { LIMITS, LOSSES, OPTIMIZERS, type TrainConfig } from './types';

export interface Matrix { data: Float64Array; rows: number; cols: number; }
export interface Split { x: Matrix; y: Matrix; }
export type Task = 'classification' | 'regression';

export interface LayerStats { gradNorm: number; deltaNorm: number; weightNorm: number; }
export interface EpochRecord {
  epoch: number;
  trainLoss: number; valLoss: number | null;
  trainAcc: number | null; valAcc: number | null;
  lr: number;
  layers: LayerStats[];
}
export interface Metrics { loss: number; accuracy: number | null; r2: number | null; mae: number | null; }

export const row = (m: Matrix, i: number): Float64Array => m.data.subarray(i * m.cols, (i + 1) * m.cols);

export function validateConfig(c: TrainConfig): string | null {
  if (!(c.learningRate > 0) || c.learningRate > 10) return 'Learning rate must be in (0, 10].';
  if (!Number.isInteger(c.batchSize) || c.batchSize < 1) return 'Batch size must be a positive integer.';
  if (!Number.isInteger(c.epochs) || c.epochs < 1 || c.epochs > LIMITS.maxEpochs) return `Epochs must be 1–${LIMITS.maxEpochs}.`;
  if (!OPTIMIZERS.includes(c.optimizer)) return 'Unknown optimizer.';
  if (!LOSSES.includes(c.loss)) return 'Unknown loss.';
  if (!Number.isInteger(c.seed)) return 'Seed must be an integer.';
  if (!(c.l1 >= 0) || !(c.l2 >= 0) || !(c.clipNorm >= 0)) return 'Regularisation values cannot be negative.';
  if (!(c.dropout >= 0 && c.dropout < 1)) return 'Dropout must be in [0, 1).';
  return null;
}

/** True when the prediction matches the target class. */
export function isCorrect(p: ArrayLike<number>, y: ArrayLike<number>): boolean {
  if (p.length === 1) return (p[0] >= 0.5) === (y[0] >= 0.5);
  let a = 0, b = 0;
  for (let i = 1; i < p.length; i++) { if (p[i] > p[a]) a = i; if (y[i] > y[b]) b = i; }
  return a === b;
}

export function evaluate(net: Network, split: Split, loss: TrainConfig['loss'], task: Task): Metrics {
  const n = split.x.rows;
  let l = 0, correct = 0, ae = 0, ssRes = 0, ssTot = 0;
  const mean = new Float64Array(split.y.cols);
  for (let i = 0; i < n; i++) { const y = row(split.y, i); for (let k = 0; k < y.length; k++) mean[k] += y[k] / n; }
  for (let i = 0; i < n; i++) {
    const y = row(split.y, i);
    const p = net.forward(row(split.x, i));
    l += sampleLoss(loss, p, y);
    if (task === 'classification') { if (isCorrect(p, y)) correct++; }
    else for (let k = 0; k < y.length; k++) { ae += Math.abs(p[k] - y[k]); ssRes += (p[k] - y[k]) ** 2; ssTot += (y[k] - mean[k]) ** 2; }
  }
  return {
    loss: l / n,
    accuracy: task === 'classification' ? correct / n : null,
    r2: task === 'regression' && ssTot > 0 ? 1 - ssRes / ssTot : null,
    mae: task === 'regression' ? ae / (n * split.y.cols) : null,
  };
}

export function scheduledLR(c: TrainConfig, epoch: number): number {
  const lr = c.learningRate;
  if (c.schedule === 'step') return lr * Math.pow(0.5, Math.floor(epoch / Math.max(1, Math.floor(c.epochs / 4))));
  if (c.schedule === 'exponential') return lr * Math.pow(0.01, epoch / c.epochs);
  if (c.schedule === 'cosine') return lr * (0.01 + 0.99 * 0.5 * (1 + Math.cos((Math.PI * epoch) / c.epochs)));
  return lr;
}

export interface BatchResult { batchLoss: number; epochRecord: EpochRecord | null; }

/** Mini-batch training. Each call to trainBatch() performs exactly one parameter update. */
export class TrainingSession {
  epoch = 0;
  batchIndex = 0;
  readonly history: EpochRecord[] = [];
  private opt: Optimizer;
  private shuffleRng: RNG;
  private dropRng: RNG;
  private order: number[] = [];
  private gradSum: number[];
  private startW: Float64Array[] = [];

  constructor(readonly net: Network, readonly cfg: TrainConfig, readonly train: Split, readonly val: Split | null, readonly task: Task) {
    const err = validateConfig(cfg)
      ?? validateLossPairing(cfg.loss, net.layers[net.layers.length - 1].activation, net.outputSize);
    if (err) throw new Error(err);
    if (train.x.rows === 0) throw new Error('The training split is empty.');
    if (train.x.cols !== net.spec.inputSize) throw new Error(`Network expects ${net.spec.inputSize} inputs but the data has ${train.x.cols} features.`);
    if (train.y.cols !== net.outputSize) throw new Error(`Network has ${net.outputSize} outputs but the targets need ${train.y.cols}.`);
    this.opt = new Optimizer(cfg.optimizer, net.layers.flatMap(l => [l.W.length, l.b.length]), cfg);
    this.shuffleRng = new RNG(cfg.seed + 1);
    this.dropRng = new RNG(cfg.seed + 2);
    this.gradSum = net.layers.map(() => 0);
  }

  get batchesPerEpoch(): number { return Math.ceil(this.train.x.rows / this.cfg.batchSize); }
  get done(): boolean { return this.epoch >= this.cfg.epochs; }

  trainBatch(): BatchResult {
    if (this.done) return { batchLoss: NaN, epochRecord: null };
    const { net, cfg, train } = this;
    if (this.batchIndex === 0) {
      this.order = this.shuffleRng.permutation(train.x.rows);
      this.gradSum.fill(0);
      this.startW = net.layers.map(l => l.W.slice());
    }
    const start = this.batchIndex * cfg.batchSize;
    const end = Math.min(start + cfg.batchSize, train.x.rows);
    const scale = 1 / (end - start);
    net.zeroGrad();
    let batchLoss = 0;
    for (let s = start; s < end; s++) {
      const i = this.order[s];
      const x = row(train.x, i), y = row(train.y, i);
      const p = net.forward(x, cfg.dropout, this.dropRng);
      batchLoss += sampleLoss(cfg.loss, p, y) * scale;
      net.backward(x, y, cfg.loss, scale);
    }
    // L1/L2 penalties act on weights only (not biases)
    if (cfg.l1 > 0 || cfg.l2 > 0) for (const L of net.layers) for (let k = 0; k < L.W.length; k++) {
      if (L.mask[k]) L.gW[k] += cfg.l2 * L.W[k] + cfg.l1 * Math.sign(L.W[k]);
    }
    let total = 0;
    net.layers.forEach((L, l) => {
      let s = 0;
      for (const g of L.gW) s += g * g;
      for (const g of L.gb) s += g * g;
      this.gradSum[l] += Math.sqrt(s);
      total += s;
    });
    total = Math.sqrt(total);
    if (cfg.clipNorm > 0 && total > cfg.clipNorm) {
      const f = cfg.clipNorm / total;
      for (const L of net.layers) { for (let k = 0; k < L.gW.length; k++) L.gW[k] *= f; for (let k = 0; k < L.gb.length; k++) L.gb[k] *= f; }
    }
    const lr = scheduledLR(cfg, this.epoch);
    this.opt.step(net.layers.flatMap(l => [l.W, l.b]), net.layers.flatMap(l => [l.gW, l.gb]), lr);
    for (const L of net.layers) for (let k = 0; k < L.W.length; k++) L.W[k] *= L.mask[k];
    if (!Number.isFinite(batchLoss) || net.layers.some(L => !L.W.every(Number.isFinite) || !L.b.every(Number.isFinite))) {
      throw new Error('Training diverged (loss or weights became non-finite). Lower the learning rate or enable gradient clipping.');
    }

    this.batchIndex++;
    let record: EpochRecord | null = null;
    if (this.batchIndex >= this.batchesPerEpoch) {
      const tr = evaluate(net, train, cfg.loss, this.task);
      const va = this.val && this.val.x.rows ? evaluate(net, this.val, cfg.loss, this.task) : null;
      record = {
        epoch: this.epoch + 1,
        trainLoss: tr.loss, valLoss: va?.loss ?? null,
        trainAcc: tr.accuracy, valAcc: va?.accuracy ?? null,
        lr,
        layers: net.layers.map((L, l) => {
          let d = 0, w = 0;
          for (let k = 0; k < L.W.length; k++) { d += (L.W[k] - this.startW[l][k]) ** 2; w += L.W[k] ** 2; }
          return { gradNorm: this.gradSum[l] / this.batchesPerEpoch, deltaNorm: Math.sqrt(d), weightNorm: Math.sqrt(w) };
        }),
      };
      this.history.push(record);
      this.epoch++;
      this.batchIndex = 0;
    }
    return { batchLoss, epochRecord: record };
  }

  trainEpoch(): EpochRecord {
    for (;;) { const r = this.trainBatch(); if (r.epochRecord) return r.epochRecord; if (this.done) throw new Error('Training already finished.'); }
  }
}
