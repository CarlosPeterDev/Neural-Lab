import { describe, expect, it } from 'vitest';
import { AdvSession, defaultAdvConfig } from '../src/adv/session';
import type { ArchName } from '../src/adv/models';
import { Network } from '../src/core/network';
import { TrainingSession } from '../src/core/trainer';
import type { LayerSpec, TrainConfig } from '../src/core/types';
import { prepare } from '../src/data/prepare';
import { buildSetup, LESSONS, score, type Ctx } from '../src/learn/lessons';

const lesson = (id: string) => LESSONS.find(l => l.id === id)!;

function start(id: string, change: { hidden?: LayerSpec[]; config?: Partial<TrainConfig> } = {}) {
  const base = lesson(id).steps.find(s => s.setup)!.setup!;
  const setup = { ...base, hidden: change.hidden ?? base.hidden, config: { ...base.config, ...change.config } };
  const w = buildSetup(setup);
  const ctx: Ctx = { ...w, history: [], runs: [], adv: { arch: 'cnn', config: defaultAdvConfig('cnn'), step: 0, valAcc: null }, flag: () => false };
  return ctx;
}
function train(ctx: Ctx, epochs = ctx.config.epochs): Ctx {
  const net = Network.fromState(ctx.network);
  const p = prepare(ctx.dataset, ctx.prep, net.outputSize);
  const s = new TrainingSession(net, ctx.config, p.train, p.val, ctx.dataset.task);
  for (let i = 0; i < epochs; i++) s.trainEpoch();
  return { ...ctx, network: net.toState(), history: s.history };
}
const passes = (id: string, step: number, ctx: Ctx) => lesson(id).steps[step].task!.check(ctx);

describe('lesson tasks behave as the text says', () => {
  it('neuron: bad start, solvable by hand, learnable by training', () => {
    const c = start('neuron');
    expect(passes('neuron', 1, c)).toBe(false);
    const hand = { ...c, network: { ...c.network, weights: [[5, 5]], biases: [[0]] } };
    expect(score(hand)).toBeGreaterThanOrEqual(0.95);
    expect(passes('neuron', 1, hand)).toBe(true);
    const fresh = { ...c, network: new Network(c.network.spec, c.config.seed).toState() };
    expect(passes('neuron', 2, train(fresh))).toBe(true);
  });
  it('loss: five epochs lower the loss', () => {
    expect(passes('loss', 1, train(start('loss'), 5))).toBe(true);
  });
  it('hidden: one neuron fails on XOR, a hidden layer succeeds', () => {
    expect(passes('hidden', 0, train(start('hidden')))).toBe(true);
    expect(passes('hidden', 1, train(start('hidden', { hidden: [{ units: 8, activation: 'relu' }] })))).toBe(true);
  });
  it('activation: linear fails on circles, relu and tanh succeed', () => {
    expect(passes('activation', 0, train(start('activation')))).toBe(true);
    for (const activation of ['relu', 'tanh'] as const) expect(passes('activation', 1, train(start('activation', { hidden: [{ units: 8, activation }] })))).toBe(true);
  });
  it('overfit: the gap appears, and L2 closes it', () => {
    expect(passes('overfit', 1, train(start('overfit')))).toBe(true);
    const reg = train(start('overfit', { config: { l2: 0.01 } }));
    const end = reg.history.at(-1)!;
    expect(end.valLoss! / end.trainLoss).toBeLessThan(2);
    expect(passes('overfit', 2, reg)).toBe(true);
  });
  it('data: choosing the stated split and scaling passes', () => {
    const c = start('data');
    expect(passes('data', 1, c)).toBe(false);
    expect(passes('data', 1, { ...c, prep: { ...c.prep, valFraction: 0.3, normalize: 'minmax' } })).toBe(true);
  });
  it('regression and multi-class targets are reachable', () => {
    const r = train(start('regression'));
    expect(score(r)).toBeGreaterThanOrEqual(0.95);
    expect(passes('regression', 1, r)).toBe(true);
    expect(passes('multiclass', 1, train(start('multiclass')))).toBe(true);
  });
});

describe('architecture lesson targets are reachable with default settings', () => {
  const cases: [string, ArchName][] = [['cnn', 'cnn'], ['memory', 'lstm'], ['memory', 'gru'], ['attention', 'transformer']];
  for (const [id, arch] of cases) it(`${arch} reaches 90%`, () => {
    const s = new AdvSession(defaultAdvConfig(arch));
    while (!s.done) s.trainStep();
    const valAcc = s.history.at(-1)!.valAcc!;
    const ctx = { adv: { arch, config: s.cfg, step: s.step, valAcc } } as Ctx;
    expect(lesson(id).steps[1].task!.check(ctx), `accuracy ${valAcc}`).toBe(true);
  }, 120000);
});

describe('lesson content', () => {
  it('has unique ids and valid quiz answers', () => {
    expect(new Set(LESSONS.map(l => l.id)).size).toBe(LESSONS.length);
    for (const l of LESSONS) for (const q of l.quiz) expect(q.options[q.answer]).toBeTruthy();
  });
});
