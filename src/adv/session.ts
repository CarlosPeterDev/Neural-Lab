import { Optimizer } from '../core/optimizers';
import { RNG } from '../core/rng';
import type { OptimizerName } from '../core/types';
import { createCNN, createRecurrent, createTransformer, type ArchName, type Introspection, type Model } from './models';
import { makeSample, TASKS, type Sample, type TaskId } from './tasks';
import { Tensor, crossEntropy, mseLoss } from './tensor';

export interface AdvConfig {
  arch: ArchName; task: TaskId; seqLen: number; vocab: number; noise: number;
  hidden: number; filters: number; dim: number; heads: number; blocks: number;
  learningRate: number; batchSize: number; steps: number; optimizer: OptimizerName; seed: number;
}

export const ARCH_TASKS: Record<ArchName, TaskId[]> = {
  cnn: ['shapes'], rnn: ['recall', 'sine'], lstm: ['recall', 'sine'], gru: ['recall', 'sine'], transformer: ['reverse', 'copy'],
};

export function defaultAdvConfig(arch: ArchName): AdvConfig {
  return {
    arch, task: ARCH_TASKS[arch][0], seqLen: arch === 'transformer' ? 5 : 10, vocab: 6,
    noise: arch === 'cnn' ? 0.15 : 0.1, hidden: 16, filters: 4, dim: 24, heads: 2, blocks: 1,
    learningRate: arch === 'transformer' ? 0.01 : 0.02, batchSize: 16, steps: arch === 'transformer' ? 500 : 300,
    optimizer: 'adam', seed: 7,
  };
}

export function validateAdv(c: AdvConfig): string | null {
  const range = (v: number, lo: number, hi: number, n: string) => (Number.isInteger(v) && v >= lo && v <= hi ? null : `${n} must be an integer from ${lo} to ${hi}.`);
  if (!ARCH_TASKS[c.arch]) return 'Unknown architecture.';
  if (!ARCH_TASKS[c.arch].includes(c.task)) return 'This task is not available for this architecture.';
  if (!(c.learningRate > 0 && c.learningRate <= 1)) return 'Learning rate must be in (0, 1].';
  if (!(c.noise >= 0 && c.noise <= 1)) return 'Noise must be in [0, 1].';
  return range(c.seqLen, 2, 30, 'Sequence length') ?? range(c.vocab, 2, 12, 'Vocabulary') ?? range(c.hidden, 2, 64, 'Hidden units')
    ?? range(c.filters, 2, 8, 'Filters') ?? range(c.dim, 4, 64, 'Model dimension') ?? range(c.heads, 1, 4, 'Heads')
    ?? range(c.blocks, 1, 2, 'Blocks') ?? range(c.batchSize, 1, 64, 'Batch size') ?? range(c.steps, 1, 5000, 'Steps')
    ?? (c.arch === 'transformer' && c.dim % c.heads ? 'Model dimension must be divisible by heads.' : null);
}

export function buildModel(c: AdvConfig): Model {
  if (c.arch === 'cnn') return createCNN({ size: 8, filters1: c.filters, filters2: c.filters * 2, classes: 4 }, c.seed);
  if (c.arch === 'transformer') return createTransformer({ vocab: c.vocab, seqLen: c.seqLen, dim: c.dim, heads: c.heads, blocks: c.blocks, ffn: c.dim * 2 }, c.seed);
  return createRecurrent({ cell: c.arch, inputSize: 1, hidden: c.hidden, outputSize: c.task === 'sine' ? 1 : 2 }, c.seed);
}

export interface AdvPoint { step: number; loss: number; valLoss: number | null; valAcc: number | null; gradNorm: number; }
export interface AdvExample { input: number[]; target: number[]; prediction: number[]; probs: number[]; inspect: Introspection[]; }

export class AdvSession {
  readonly model: Model;
  step = 0;
  readonly history: AdvPoint[] = [];
  private opt: Optimizer;
  private data: RNG;
  private valSet: Sample[];

  constructor(readonly cfg: AdvConfig) {
    const err = validateAdv(cfg);
    if (err) throw new Error(err);
    this.model = buildModel(cfg);
    this.opt = new Optimizer(cfg.optimizer, this.model.params.map(p => p.data.length));
    this.data = new RNG(cfg.seed + 11);
    const v = new RNG(cfg.seed + 99991);
    this.valSet = Array.from({ length: 100 }, () => makeSample(cfg.task, v, cfg));
  }

  get paramCount(): number { return this.model.params.reduce((s, p) => s + p.data.length, 0); }
  get done(): boolean { return this.step >= this.cfg.steps; }

  private lossOf(out: Tensor, batch: Sample[]): Tensor {
    const targets = batch.flatMap(s => s.target);
    return TASKS[this.cfg.task].kind === 'regression' ? mseLoss(out, targets) : crossEntropy(out, targets);
  }

  /** Accuracy (or null for regression) and loss on the fixed held-out set. */
  evaluate(): { loss: number; acc: number | null } {
    let loss = 0, correct = 0, total = 0;
    const kind = TASKS[this.cfg.task].kind;
    for (let i = 0; i < this.valSet.length; i += 25) {
      const batch = this.valSet.slice(i, i + 25);
      const out = this.model.forward(batch.map(s => s.input));
      loss += this.lossOf(out, batch).data[0] * (batch.length / this.valSet.length);
      if (kind !== 'regression') {
        batch.flatMap(s => s.target).forEach((t, r) => {
          let best = 0;
          for (let j = 1; j < out.cols; j++) if (out.data[r * out.cols + j] > out.data[r * out.cols + best]) best = j;
          if (best === t) correct++;
          total++;
        });
      }
    }
    return { loss, acc: total ? correct / total : null };
  }

  trainStep(): AdvPoint {
    const batch = Array.from({ length: this.cfg.batchSize }, () => makeSample(this.cfg.task, this.data, this.cfg));
    const { params } = this.model;
    for (const p of params) p.grad.fill(0);
    const loss = this.lossOf(this.model.forward(batch.map(s => s.input)), batch);
    loss.backward();
    let norm = 0;
    for (const p of params) for (const g of p.grad) norm += g * g;
    norm = Math.sqrt(norm);
    if (!Number.isFinite(loss.data[0]) || !Number.isFinite(norm)) throw new Error('Training diverged. Lower the learning rate.');
    // clip to a global norm of 5 (recurrent nets are prone to exploding gradients)
    if (norm > 5) for (const p of params) for (let i = 0; i < p.grad.length; i++) p.grad[i] *= 5 / norm;
    this.opt.step(params.map(p => p.data), params.map(p => p.grad), this.cfg.learningRate);
    this.step++;
    const evalNow = this.step % 10 === 0 || this.step === 1 || this.done;
    const v = evalNow ? this.evaluate() : null;
    const point = { step: this.step, loss: loss.data[0], valLoss: v?.loss ?? null, valAcc: v?.acc ?? null, gradNorm: norm };
    this.history.push(point);
    return point;
  }

  /** Runs one held-out sample and returns predictions plus internal activations. */
  example(index: number): AdvExample {
    const s = this.valSet[((index % this.valSet.length) + this.valSet.length) % this.valSet.length];
    const inspect: Introspection[] = [];
    const out = this.model.forward([s.input], inspect);
    const kind = TASKS[this.cfg.task].kind;
    const prediction: number[] = [], probs: number[] = [];
    for (let r = 0; r < out.rows; r++) {
      const rowv = Array.from(out.data.subarray(r * out.cols, (r + 1) * out.cols));
      if (kind === 'regression') { prediction.push(rowv[0]); continue; }
      const m = Math.max(...rowv), e = rowv.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0);
      const pr = e.map(v => v / z);
      prediction.push(pr.indexOf(Math.max(...pr)));
      if (r === 0) probs.push(...pr);
    }
    return { input: Array.from(s.input), target: s.target, prediction, probs, inspect };
  }
}
