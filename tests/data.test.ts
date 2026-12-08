import { describe, expect, it } from 'vitest';
import { Network } from '../src/core/network';
import { DEFAULT_CONFIG } from '../src/core/types';
import { datasetFromCSV, datasetToCSV, parseCSV } from '../src/data/csv';
import { GENERATORS, generate, type GeneratorId } from '../src/data/generators';
import { prepare, validateDataset } from '../src/data/prepare';
import { DEFAULT_PREP } from '../src/data/types';
import { exportExperiment, exportModel, importDataset, importExperiment, importModel } from '../src/storage/schema';

describe('generators', () => {
  for (const id of Object.keys(GENERATORS) as GeneratorId[]) {
    it(`${id} is valid and reproducible`, () => {
      const a = generate(id, { samples: 100, noise: 0.1, seed: 3 });
      expect(validateDataset(a)).toBeNull();
      expect(a.x.length).toBe(100);
      expect(generate(id, { samples: 100, noise: 0.1, seed: 3 })).toEqual(a);
      expect(generate(id, { samples: 100, noise: 0.1, seed: 4 })).not.toEqual(a);
    });
  }
});

describe('preprocessing', () => {
  const d = generate('moons', { samples: 100, noise: 0.1, seed: 1 });
  it('splits without overlap and normalises with train statistics only', () => {
    const p = prepare(d, { ...DEFAULT_PREP, valFraction: 0.2, testFraction: 0.1 }, 1);
    expect([p.train.x.rows, p.val.x.rows, p.test.x.rows]).toEqual([70, 20, 10]);
    expect(new Set([...p.indices.train, ...p.indices.val, ...p.indices.test]).size).toBe(100);
    for (let c = 0; c < 2; c++) {
      let m = 0;
      for (let r = 0; r < 70; r++) m += p.train.x.data[r * 2 + c] / 70;
      expect(m).toBeCloseTo(0, 10);
    }
  });
  it('min-max maps training data to [0, 1]', () => {
    const p = prepare(d, { ...DEFAULT_PREP, normalize: 'minmax' }, 1);
    expect(Math.min(...p.train.x.data)).toBeCloseTo(0, 12);
    expect(Math.max(...p.train.x.data)).toBeCloseTo(1, 12);
  });
  it('one-hot encodes when there are several outputs', () => {
    const p = prepare(generate('clusters', { samples: 30, noise: 0, seed: 1, classes: 3 }), DEFAULT_PREP, 3);
    expect(p.train.y.cols).toBe(3);
    expect(Array.from(p.train.y.data.slice(0, 3)).reduce((a, b) => a + b)).toBe(1);
  });
  it('rejects impossible splits and bad rows', () => {
    expect(() => prepare(d, { ...DEFAULT_PREP, valFraction: 0.7, testFraction: 0.4 }, 1)).toThrow();
    expect(validateDataset({ ...d, x: [[1, NaN]], y: [0] })).toMatch(/Row 1/);
    expect(validateDataset({ ...d, x: [[1, 2]], y: [5] })).toMatch(/unknown class/);
  });
});

describe('CSV', () => {
  it('parses quotes, delimiters and CRLF', () => {
    const t = parseCSV('a;b;label\r\n1;2;"x;y"\r\n3;4;"say ""hi"""\r\n');
    expect(t.header).toEqual(['a', 'b', 'label']);
    expect(t.rows.map(r => r[2])).toEqual(['x;y', 'say "hi"']);
  });
  it('rejects ragged rows, unterminated quotes and non-numeric features', () => {
    expect(() => parseCSV('a,b\n1')).toThrow(/Row 2/);
    expect(() => parseCSV('a,b\n1,"2')).toThrow(/unterminated/);
    const t = parseCSV('a,b\nfoo,1\nbar,2');
    expect(() => datasetFromCSV(t, { features: [0], label: 1, task: 'regression', missing: 'drop', name: 'n' })).toThrow(/not numeric/);
  });
  it('handles missing values and round-trips', () => {
    const t = parseCSV('a,b,kind\n1,2,cat\n,3,dog\n3,4,cat\n5,6,dog\n7,8,cat');
    const sel = { features: [0, 1], label: 2, task: 'classification' as const, name: 'pets' };
    expect(datasetFromCSV(t, { ...sel, missing: 'drop' }).dropped).toBe(1);
    const m = datasetFromCSV(t, { ...sel, missing: 'mean' });
    expect(m.imputed).toBe(1);
    expect(m.dataset.x[1][0]).toBe(4);
    const again = datasetFromCSV(parseCSV(datasetToCSV(m.dataset)), { ...sel, missing: 'drop' });
    expect(again.dataset.x).toEqual(m.dataset.x);
    expect(again.dataset.y).toEqual(m.dataset.y);
  });
});

describe('import / export', () => {
  const network = new Network({ inputSize: 2, init: 'auto', layers: [{ units: 3, activation: 'tanh' }, { units: 1, activation: 'sigmoid' }] }, 8).toState();
  it('round-trips a model and an experiment exactly', () => {
    expect(importModel(exportModel(network, DEFAULT_CONFIG)).network).toEqual(network);
    const e = importExperiment(exportExperiment({ id: 'a', name: 'n', notes: '', createdAt: 1, updatedAt: 1, network, config: DEFAULT_CONFIG, prep: DEFAULT_PREP, dataset: generate('xor', { samples: 10, noise: 0, seed: 1 }), runs: [] }));
    expect(e.network).toEqual(network);
    expect(e.id).not.toBe('a');
  });
  it('rejects malformed files', () => {
    expect(() => importModel('nope')).toThrow(/valid JSON/);
    expect(() => importModel('{"kind":"other"}')).toThrow(/not a/);
    expect(() => importDataset('{"kind":"nnlab.dataset","dataset":{}}')).toThrow();
    const bad = { ...network, weights: [[1], [1]] };
    expect(() => importModel(exportModel(bad, DEFAULT_CONFIG))).toThrow(/shape/);
    const huge = { ...network, spec: { ...network.spec, layers: [{ units: 1e9, activation: 'relu' as const }] } };
    expect(() => importModel(exportModel(huge, DEFAULT_CONFIG))).toThrow(/units/);
  });
});
