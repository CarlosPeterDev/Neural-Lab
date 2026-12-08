import { describe, expect, it } from 'vitest';
import { Network } from '../src/core/network';
import { evaluate, TrainingSession } from '../src/core/trainer';
import { DEFAULT_CONFIG, type NetworkSpec, type OptimizerName, type TrainConfig } from '../src/core/types';
import { generate, type GeneratorId } from '../src/data/generators';
import { prepare } from '../src/data/prepare';
import { DEFAULT_PREP } from '../src/data/types';
import { createTrainController } from '../src/worker/trainController';
import type { FromWorker } from '../src/worker/protocol';

function fit(id: GeneratorId, outputs: NetworkSpec['layers'][number], cfg: Partial<TrainConfig>, hidden = [8, 8]) {
  const d = generate(id, { samples: 300, noise: 0.05, seed: 2, classes: 3 });
  const net = new Network({ inputSize: d.featureNames.length, init: 'auto', layers: [...hidden.map(units => ({ units, activation: 'tanh' as const })), outputs] }, 42);
  const p = prepare(d, DEFAULT_PREP, net.outputSize);
  const config = { ...DEFAULT_CONFIG, ...cfg };
  const s = new TrainingSession(net, config, p.train, p.val, d.task);
  const before = evaluate(net, p.train, config.loss, d.task);
  while (!s.done) s.trainBatch();
  return { s, net, before, test: evaluate(net, p.test, config.loss, d.task) };
}
const sig = { units: 1, activation: 'sigmoid' as const };

describe('networks learn known datasets', () => {
  for (const id of ['linear', 'xor', 'circles', 'moons'] as GeneratorId[]) {
    it(`learns ${id}`, () => {
      const r = fit(id, sig, { epochs: 150 });
      expect(r.test.accuracy!).toBeGreaterThan(0.9);
      expect(r.s.history.at(-1)!.trainLoss).toBeLessThan(r.before.loss / 2);
    });
  }
  it('learns 3-class clusters with softmax', () => expect(fit('clusters', { units: 3, activation: 'softmax' }, { epochs: 80, loss: 'cce' }).test.accuracy!).toBeGreaterThan(0.9));
  it('fits a sine regression', () => expect(fit('sine', { units: 1, activation: 'linear' }, { epochs: 300, loss: 'mse', learningRate: 0.01 }, [16, 16]).test.r2!).toBeGreaterThan(0.9));
  const lrs: Record<OptimizerName, number> = { sgd: 0.3, momentum: 0.05, rmsprop: 0.01, adam: 0.03 };
  for (const [optimizer, learningRate] of Object.entries(lrs) as [OptimizerName, number][]) {
    it(`${optimizer} learns moons`, () => expect(fit('moons', sig, { optimizer, learningRate, epochs: 200 }).test.accuracy!).toBeGreaterThan(0.85));
  }
});

describe('training behaviour', () => {
  it('is reproducible for a seed, including dropout', () => {
    const a = fit('moons', sig, { epochs: 10, dropout: 0.2 }), b = fit('moons', sig, { epochs: 10, dropout: 0.2 });
    expect(a.net.toState()).toEqual(b.net.toState());
    expect(a.s.history).toEqual(b.s.history);
    expect(fit('moons', sig, { epochs: 10, dropout: 0.2, seed: 7 }).net.toState()).not.toEqual(a.net.toState());
  });
  it('L2 shrinks weights and L1 shrinks the absolute sum', () => {
    const sum = (n: Network) => n.layers.reduce((s, L) => s + L.W.reduce((t, w) => t + Math.abs(w), 0), 0);
    const base = sum(fit('moons', sig, { epochs: 60 }).net);
    expect(sum(fit('moons', sig, { epochs: 60, l2: 0.05 }).net)).toBeLessThan(base);
    expect(sum(fit('moons', sig, { epochs: 60, l1: 0.01 }).net)).toBeLessThan(base);
  });
  it('removed connections stay at zero', () => {
    const d = generate('xor', { samples: 50, noise: 0, seed: 1 });
    const net = new Network({ inputSize: 2, init: 'auto', layers: [{ units: 4, activation: 'tanh' }, sig] }, 1);
    net.layers[0].mask[0] = 0; net.layers[0].W[0] = 0;
    const p = prepare(d, DEFAULT_PREP, 1);
    const s = new TrainingSession(net, { ...DEFAULT_CONFIG, epochs: 5, l2: 0.1 }, p.train, p.val, d.task);
    while (!s.done) s.trainBatch();
    expect(net.layers[0].W[0]).toBe(0);
  });
  it('reports divergence instead of continuing', () => {
    const d = generate('poly', { samples: 50, noise: 0, seed: 1 });
    const net = new Network({ inputSize: 1, init: 'auto', layers: [{ units: 8, activation: 'relu' }, { units: 8, activation: 'relu' }, { units: 1, activation: 'linear' }] }, 1);
    const p = prepare(d, DEFAULT_PREP, 1);
    const s = new TrainingSession(net, { ...DEFAULT_CONFIG, loss: 'mse', optimizer: 'sgd', learningRate: 10, epochs: 100 }, p.train, p.val, d.task);
    expect(() => { while (!s.done) s.trainBatch(); }).toThrow(/diverged/);
  });
  it('rejects mismatched networks', () => {
    expect(() => fit('moons', { units: 3, activation: 'softmax' }, { loss: 'cce' })).toThrow(/outputs/);
    expect(() => fit('moons', { units: 1, activation: 'linear' }, { loss: 'bce' })).toThrow(/Sigmoid/);
  });
});

describe('worker controller', () => {
  function setup(epochs: number) {
    const out: FromWorker[] = [], queue: (() => void)[] = [];
    let t = 0;
    const h = createTrainController(m => out.push(m), f => queue.push(f), () => (t += 5));
    const d = generate('xor', { samples: 100, noise: 0, seed: 1 });
    const state = new Network({ inputSize: 2, init: 'auto', layers: [{ units: 4, activation: 'tanh' }, sig] }, 1).toState();
    h({ type: 'init', runId: 1, job: { state, config: { ...DEFAULT_CONFIG, epochs }, dataset: d, prep: DEFAULT_PREP, boundaryRes: 8, snapshotMs: 0 } });
    const last = () => { const m = out.at(-1)!; if (m.type !== 'snapshot') throw new Error(m.message); return m.snapshot; };
    const records = () => out.flatMap(m => (m.type === 'snapshot' ? m.snapshot.newRecords : []));
    return { h, queue, last, records, out };
  }
  it('runs, pauses, resumes and finishes with each epoch reported once', () => {
    const c = setup(6);
    c.h({ type: 'run' });
    c.queue.shift()!();
    c.h({ type: 'pause' });
    expect(c.last().status).toBe('paused');
    const at = c.last().epoch;
    while (c.queue.length) c.queue.shift()!();
    expect(c.last().epoch).toBe(at);
    c.h({ type: 'run' });
    while (c.queue.length) c.queue.shift()!();
    expect(c.last().status).toBe('done');
    expect(c.records().map(r => r.epoch)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(c.last().test).not.toBeNull();
    expect(c.last().boundary?.kind).toBe('grid');
  });
  it('single batch steps and stop', () => {
    const c = setup(50);
    c.h({ type: 'step', unit: 'batch' });
    expect(c.last().batch).toBe(1);
    c.h({ type: 'step', unit: 'epoch' });
    expect(c.last().epoch).toBe(1);
    c.h({ type: 'stop' });
    c.h({ type: 'run' });
    expect(c.last().status).toBe('stopped');
    expect(c.queue.length).toBe(0);
  });
});
