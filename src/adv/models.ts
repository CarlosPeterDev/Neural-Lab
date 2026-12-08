import { RNG } from '../core/rng';
import { Tensor, add, concatCols, conv2d, gatherRows, layerNorm, matmul, maxPool2, mul, oneMinus, relu, scale, sigmoid, softmaxRows, tanh, transpose, reshape } from './tensor';

export type ArchName = 'cnn' | 'rnn' | 'lstm' | 'gru' | 'transformer';
export const ARCH_LABELS: Record<ArchName, string> = { cnn: 'CNN', rnn: 'Vanilla RNN', lstm: 'LSTM', gru: 'GRU', transformer: 'Transformer' };

class ParamStore {
  params: Tensor[] = [];
  names: string[] = [];
  constructor(private rng: RNG) {}
  make(name: string, rows: number, cols: number, std: number, fill = 0): Tensor {
    const t = new Tensor(rows, cols);
    for (let i = 0; i < t.data.length; i++) t.data[i] = std > 0 ? this.rng.normal() * std : fill;
    this.params.push(t); this.names.push(name);
    return t;
  }
}

export interface Introspection { title: string; rows: number; cols: number; values: number[]; signed: boolean; }

export interface Model {
  params: Tensor[];
  names: string[];
  /** Output shape depends on the model: CNN [B,classes]; recurrent [B,out]; Transformer [B·T,vocab]. */
  forward(inputs: Float64Array[], inspect?: Introspection[]): Tensor;
}

export interface CNNOpts { size: number; filters1: number; filters2: number; classes: number; }
export function createCNN(o: CNNOpts, seed: number): Model {
  const p = new ParamStore(new RNG(seed));
  const { size: S, filters1: f1, filters2: f2, classes } = o;
  const k1 = p.make('conv1.kernels', f1, 9, Math.sqrt(2 / 9)), b1 = p.make('conv1.bias', 1, f1, 0);
  const k2 = p.make('conv2.kernels', f2, f1 * 9, Math.sqrt(2 / (f1 * 9))), b2 = p.make('conv2.bias', 1, f2, 0);
  const s4 = S >> 2, flat = f2 * s4 * s4;
  const W = p.make('dense.weights', flat, classes, Math.sqrt(1 / flat)), b = p.make('dense.bias', 1, classes, 0);
  return {
    params: p.params, names: p.names,
    forward(inputs, inspect) {
      const x = new Tensor(inputs.length, S * S);
      inputs.forEach((img, i) => x.data.set(img, i * S * S));
      const c1 = relu(conv2d(x, k1, b1, 1, S, S, 3));
      const p1 = maxPool2(c1, f1, S, S);
      const c2 = relu(conv2d(p1, k2, b2, f1, S >> 1, S >> 1, 3));
      const p2 = maxPool2(c2, f2, S >> 1, S >> 1);
      if (inspect) {
        for (let f = 0; f < f1; f++) inspect.push({ title: `Conv1 kernel ${f + 1}`, rows: 3, cols: 3, values: Array.from(k1.data.subarray(f * 9, f * 9 + 9)), signed: true });
        for (let f = 0; f < f1; f++) inspect.push({ title: `Conv1 feature map ${f + 1}`, rows: S, cols: S, values: Array.from(c1.data.subarray(f * S * S, (f + 1) * S * S)), signed: false });
        const h = S >> 1;
        for (let f = 0; f < f2; f++) inspect.push({ title: `Conv2 feature map ${f + 1}`, rows: h, cols: h, values: Array.from(c2.data.subarray(f * h * h, (f + 1) * h * h)), signed: false });
      }
      return add(matmul(p2, W), b);
    },
  };
}

export interface RecurrentOpts { cell: 'rnn' | 'lstm' | 'gru'; inputSize: number; hidden: number; outputSize: number; }
export function createRecurrent(o: RecurrentOpts, seed: number): Model {
  const p = new ParamStore(new RNG(seed));
  const { cell, inputSize: D, hidden: H, outputSize: O } = o;
  const gates = cell === 'lstm' ? ['forget', 'input', 'candidate', 'output'] : cell === 'gru' ? ['update', 'reset', 'candidate'] : ['hidden'];
  const g = gates.map(n => ({
    W: p.make(`${n}.weights`, D + H, H, Math.sqrt(1 / (D + H))),
    // forget-gate bias starts at 1 so memory is retained early in training
    b: p.make(`${n}.bias`, 1, H, 0, n === 'forget' ? 1 : 0),
  }));
  const Wy = p.make('output.weights', H, O, Math.sqrt(1 / H)), by = p.make('output.bias', 1, O, 0);
  const lin = (i: number, x: Tensor) => add(matmul(x, g[i].W), g[i].b);
  return {
    params: p.params, names: p.names,
    /** inputs[b] is a flattened [T, D] sequence. */
    forward(inputs, inspect) {
      const B = inputs.length, T = inputs[0].length / D;
      let h = new Tensor(B, H), c = new Tensor(B, H);
      const states: number[] = [];
      for (let t = 0; t < T; t++) {
        const x = new Tensor(B, D);
        inputs.forEach((s, i) => x.data.set(s.subarray(t * D, (t + 1) * D), i * D));
        const xh = concatCols([x, h]);
        if (cell === 'rnn') h = tanh(lin(0, xh));
        else if (cell === 'lstm') {
          const f = sigmoid(lin(0, xh)), i = sigmoid(lin(1, xh)), cand = tanh(lin(2, xh)), out = sigmoid(lin(3, xh));
          c = add(mul(f, c), mul(i, cand));
          h = mul(out, tanh(c));
        } else {
          const z = sigmoid(lin(0, xh)), r = sigmoid(lin(1, xh));
          const cand = tanh(lin(2, concatCols([x, mul(r, h)])));
          h = add(mul(oneMinus(z), h), mul(z, cand));
        }
        if (inspect) states.push(...h.data.subarray(0, H));
      }
      if (inspect) inspect.push({ title: 'Hidden state over time (rows = steps, columns = units)', rows: T, cols: H, values: states, signed: true });
      return add(matmul(h, Wy), by);
    },
  };
}

export interface TransformerOpts { vocab: number; seqLen: number; dim: number; heads: number; blocks: number; ffn: number; }
export function createTransformer(o: TransformerOpts, seed: number): Model {
  const { vocab, seqLen: T, dim: D, heads, blocks, ffn } = o;
  if (D % heads !== 0) throw new Error('Transformer dimension must be divisible by the number of heads.');
  const p = new ParamStore(new RNG(seed));
  const dk = D / heads;
  const emb = p.make('token.embedding', vocab, D, 0.2), pos = p.make('position.embedding', T, D, 0.2);
  const bs = Array.from({ length: blocks }, (_, b) => ({
    n1g: p.make(`block${b}.norm1.gain`, 1, D, 0, 1), n1b: p.make(`block${b}.norm1.bias`, 1, D, 0),
    heads: Array.from({ length: heads }, (_, h) => ({
      q: p.make(`block${b}.head${h}.query`, D, dk, Math.sqrt(1 / D)),
      k: p.make(`block${b}.head${h}.key`, D, dk, Math.sqrt(1 / D)),
      v: p.make(`block${b}.head${h}.value`, D, dk, Math.sqrt(1 / D)),
    })),
    o: p.make(`block${b}.attention.out`, D, D, Math.sqrt(1 / D)),
    n2g: p.make(`block${b}.norm2.gain`, 1, D, 0, 1), n2b: p.make(`block${b}.norm2.bias`, 1, D, 0),
    f1: p.make(`block${b}.ffn1.weights`, D, ffn, Math.sqrt(2 / D)), f1b: p.make(`block${b}.ffn1.bias`, 1, ffn, 0),
    f2: p.make(`block${b}.ffn2.weights`, ffn, D, Math.sqrt(1 / ffn)), f2b: p.make(`block${b}.ffn2.bias`, 1, D, 0),
  }));
  const ng = p.make('final.norm.gain', 1, D, 0, 1), nb = p.make('final.norm.bias', 1, D, 0);
  const Wy = p.make('output.weights', D, vocab, Math.sqrt(1 / D)), by = p.make('output.bias', 1, vocab, 0);
  const positions = Array.from({ length: T }, (_, i) => i);

  function one(tokens: Float64Array, inspect?: Introspection[]): Tensor {
    let x = add(gatherRows(emb, tokens), gatherRows(pos, positions));
    bs.forEach((B, bi) => {
      const n = layerNorm(x, B.n1g, B.n1b);
      const outs = B.heads.map((h, hi) => {
        const att = softmaxRows(scale(matmul(matmul(n, h.q), transpose(matmul(n, h.k))), 1 / Math.sqrt(dk)));
        if (inspect) inspect.push({ title: `Block ${bi + 1} · head ${hi + 1} attention (row attends to column)`, rows: T, cols: T, values: Array.from(att.data), signed: false });
        return matmul(att, matmul(n, h.v));
      });
      x = add(x, matmul(concatCols(outs), B.o));
      const m = layerNorm(x, B.n2g, B.n2b);
      x = add(x, add(matmul(relu(add(matmul(m, B.f1), B.f1b)), B.f2), B.f2b));
    });
    return add(matmul(layerNorm(x, ng, nb), Wy), by);
  }

  return {
    params: p.params, names: p.names,
    forward(inputs, inspect) {
      const outs = inputs.map((s, i) => one(s, i === 0 ? inspect : undefined));
      // stack the [T, vocab] results into [B·T, vocab]
      const flat = concatCols(outs.map(t => reshape(t, 1, T * vocab)));
      return reshape(flat, inputs.length * T, vocab);
    },
  };
}
