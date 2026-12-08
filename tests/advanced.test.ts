import { describe, expect, it } from 'vitest';
import { AdvSession, buildModel, defaultAdvConfig, validateAdv, type AdvConfig } from '../src/adv/session';
import { makeSample, TASKS } from '../src/adv/tasks';
import { Tensor, crossEntropy, mseLoss } from '../src/adv/tensor';
import { RNG } from '../src/core/rng';
import type { ArchName } from '../src/adv/models';

const small: Partial<AdvConfig> = { hidden: 5, filters: 2, dim: 8, heads: 2, seqLen: 4, vocab: 4 };

describe('autograd gradients for every advanced architecture', () => {
  for (const arch of ['cnn', 'rnn', 'lstm', 'gru', 'transformer'] as ArchName[]) {
    it(arch, () => {
      const cfg = { ...defaultAdvConfig(arch), ...small, blocks: arch === 'transformer' ? 2 : 1 };
      const model = buildModel(cfg);
      const rng = new RNG(1);
      const batch = [makeSample(cfg.task, rng, cfg), makeSample(cfg.task, rng, cfg)];
      const targets = batch.flatMap(s => s.target);
      const run = (): Tensor => {
        const out = model.forward(batch.map(s => s.input));
        return TASKS[cfg.task].kind === 'regression' ? mseLoss(out, targets) : crossEntropy(out, targets);
      };
      run().backward();
      const grads = model.params.map(p => p.grad.slice());
      const h = 1e-5, pick = new RNG(2);
      model.params.forEach((p, pi) => {
        for (let k = 0; k < 4; k++) {
          const i = pick.int(p.data.length), v = p.data[i];
          p.data[i] = v + h; const hi = run().data[0];
          p.data[i] = v - h; const lo = run().data[0];
          p.data[i] = v;
          const num = (hi - lo) / (2 * h);
          expect(Math.abs(num - grads[pi][i]) / Math.max(1e-3, Math.abs(num) + Math.abs(grads[pi][i])), `${model.names[pi]}[${i}]`).toBeLessThan(1e-3);
        }
      });
    });
  }
});

function train(cfg: AdvConfig) {
  const s = new AdvSession(cfg);
  while (!s.done) s.trainStep();
  return s;
}

describe('advanced architectures learn their tasks', () => {
  it('CNN classifies shapes', () => expect(train(defaultAdvConfig('cnn')).evaluate().acc!).toBeGreaterThan(0.9), 120_000);
  for (const arch of ['rnn', 'lstm', 'gru'] as ArchName[]) {
    it(`${arch} remembers the first symbol`, () => expect(train(defaultAdvConfig(arch)).evaluate().acc!).toBeGreaterThan(0.9), 120_000);
    it(`${arch} forecasts a sine wave`, () => expect(train({ ...defaultAdvConfig(arch), task: 'sine', steps: 500 }).evaluate().loss).toBeLessThan(0.05), 120_000);
  }
  it('Transformer reverses sequences', () => expect(train(defaultAdvConfig('transformer')).evaluate().acc!).toBeGreaterThan(0.9), 180_000);
  it('is reproducible and validates input', () => {
    const c = { ...defaultAdvConfig('gru'), steps: 15 };
    expect(train(c).history).toEqual(train(c).history);
    expect(validateAdv({ ...c, task: 'shapes' })).toMatch(/not available/);
    expect(validateAdv({ ...defaultAdvConfig('transformer'), dim: 10, heads: 3 })).toMatch(/divisible/);
  });
});
