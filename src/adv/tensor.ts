/**
 * Minimal reverse-mode autograd over row-major 2-D tensors, used by the CNN, recurrent and
 * Transformer models. Every op has an explicit backward rule; tests check them numerically.
 */
export class Tensor {
  data: Float64Array;
  grad: Float64Array;
  parents: Tensor[] = [];
  back: (() => void) | null = null;
  constructor(readonly rows: number, readonly cols: number, data?: Float64Array) {
    this.data = data ?? new Float64Array(rows * cols);
    if (this.data.length !== rows * cols) throw new Error(`Tensor data length ${this.data.length} != ${rows}x${cols}`);
    this.grad = new Float64Array(rows * cols);
  }
  backward(): void {
    const order: Tensor[] = [], seen = new Set<Tensor>();
    const stack: [Tensor, boolean][] = [[this, false]];
    while (stack.length) {
      const [t, expanded] = stack.pop()!;
      if (expanded) { order.push(t); continue; }
      if (seen.has(t)) continue;
      seen.add(t);
      stack.push([t, true]);
      for (const p of t.parents) if (!seen.has(p)) stack.push([p, false]);
    }
    this.grad.fill(1);
    for (let i = order.length - 1; i >= 0; i--) order[i].back?.();
  }
}

function node(rows: number, cols: number, parents: Tensor[], back: (o: Tensor) => void): Tensor {
  const o = new Tensor(rows, cols);
  o.parents = parents;
  o.back = () => back(o);
  return o;
}
const assert = (c: boolean, m: string) => { if (!c) throw new Error(m); };

export function matmul(a: Tensor, b: Tensor): Tensor {
  assert(a.cols === b.rows, `matmul ${a.rows}x${a.cols} · ${b.rows}x${b.cols}`);
  const n = a.rows, k = a.cols, m = b.cols;
  const o = node(n, m, [a, b], out => {
    for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) {
      let s = 0;
      const av = a.data[i * k + p];
      for (let j = 0; j < m; j++) { const g = out.grad[i * m + j]; s += g * b.data[p * m + j]; b.grad[p * m + j] += g * av; }
      a.grad[i * k + p] += s;
    }
  });
  for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) {
    const av = a.data[i * k + p];
    for (let j = 0; j < m; j++) o.data[i * m + j] += av * b.data[p * m + j];
  }
  return o;
}

/** Elementwise add; b may be a single row that is broadcast over the rows of a. */
export function add(a: Tensor, b: Tensor): Tensor {
  assert(a.cols === b.cols && (b.rows === a.rows || b.rows === 1), 'add shape mismatch');
  const br = b.rows === 1 && a.rows !== 1;
  const o = node(a.rows, a.cols, [a, b], out => {
    for (let i = 0; i < out.data.length; i++) { a.grad[i] += out.grad[i]; b.grad[br ? i % a.cols : i] += out.grad[i]; }
  });
  for (let i = 0; i < o.data.length; i++) o.data[i] = a.data[i] + b.data[br ? i % a.cols : i];
  return o;
}

export function mul(a: Tensor, b: Tensor): Tensor {
  assert(a.rows === b.rows && a.cols === b.cols, 'mul shape mismatch');
  const o = node(a.rows, a.cols, [a, b], out => {
    for (let i = 0; i < out.data.length; i++) { a.grad[i] += out.grad[i] * b.data[i]; b.grad[i] += out.grad[i] * a.data[i]; }
  });
  for (let i = 0; i < o.data.length; i++) o.data[i] = a.data[i] * b.data[i];
  return o;
}

function unary(a: Tensor, f: (x: number) => number, df: (x: number, y: number) => number): Tensor {
  const o = node(a.rows, a.cols, [a], out => {
    for (let i = 0; i < out.data.length; i++) a.grad[i] += out.grad[i] * df(a.data[i], out.data[i]);
  });
  for (let i = 0; i < o.data.length; i++) o.data[i] = f(a.data[i]);
  return o;
}
export const tanh = (a: Tensor) => unary(a, Math.tanh, (_, y) => 1 - y * y);
export const sigmoid = (a: Tensor) => unary(a, x => 1 / (1 + Math.exp(-x)), (_, y) => y * (1 - y));
export const relu = (a: Tensor) => unary(a, x => (x > 0 ? x : 0), x => (x > 0 ? 1 : 0));
export const oneMinus = (a: Tensor) => unary(a, x => 1 - x, () => -1);
export const scale = (a: Tensor, s: number) => unary(a, x => x * s, () => s);

export function transpose(a: Tensor): Tensor {
  const r = a.rows, c = a.cols;
  const o = node(c, r, [a], out => { for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) a.grad[i * c + j] += out.grad[j * r + i]; });
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) o.data[j * r + i] = a.data[i * c + j];
  return o;
}

export function reshape(a: Tensor, rows: number, cols: number): Tensor {
  assert(rows * cols === a.data.length, 'reshape size mismatch');
  const o = node(rows, cols, [a], out => { for (let i = 0; i < out.grad.length; i++) a.grad[i] += out.grad[i]; });
  o.data.set(a.data);
  return o;
}

export function softmaxRows(a: Tensor): Tensor {
  const r = a.rows, c = a.cols;
  const o = node(r, c, [a], out => {
    for (let i = 0; i < r; i++) {
      let dot = 0;
      for (let j = 0; j < c; j++) dot += out.grad[i * c + j] * out.data[i * c + j];
      for (let j = 0; j < c; j++) a.grad[i * c + j] += out.data[i * c + j] * (out.grad[i * c + j] - dot);
    }
  });
  for (let i = 0; i < r; i++) {
    let m = -Infinity, s = 0;
    for (let j = 0; j < c; j++) m = Math.max(m, a.data[i * c + j]);
    for (let j = 0; j < c; j++) { const v = Math.exp(a.data[i * c + j] - m); o.data[i * c + j] = v; s += v; }
    for (let j = 0; j < c; j++) o.data[i * c + j] /= s;
  }
  return o;
}

export function concatCols(parts: Tensor[]): Tensor {
  const rows = parts[0].rows, cols = parts.reduce((s, p) => s + p.cols, 0);
  const o = node(rows, cols, parts, out => {
    let off = 0;
    for (const p of parts) {
      for (let i = 0; i < rows; i++) for (let j = 0; j < p.cols; j++) p.grad[i * p.cols + j] += out.grad[i * cols + off + j];
      off += p.cols;
    }
  });
  let off = 0;
  for (const p of parts) {
    assert(p.rows === rows, 'concat row mismatch');
    for (let i = 0; i < rows; i++) o.data.set(p.data.subarray(i * p.cols, (i + 1) * p.cols), i * cols + off);
    off += p.cols;
  }
  return o;
}

/** Selects rows by index (embedding lookup); repeated indices accumulate gradient. */
export function gatherRows(a: Tensor, idx: ArrayLike<number>): Tensor {
  const c = a.cols;
  const ids = Array.from(idx);
  const o = node(ids.length, c, [a], out => {
    ids.forEach((r, i) => { for (let j = 0; j < c; j++) a.grad[r * c + j] += out.grad[i * c + j]; });
  });
  ids.forEach((r, i) => { assert(r >= 0 && r < a.rows, 'row index out of range'); o.data.set(a.data.subarray(r * c, (r + 1) * c), i * c); });
  return o;
}

/** Layer normalisation of each row with learnable gain and bias (1×cols). */
export function layerNorm(a: Tensor, gain: Tensor, bias: Tensor): Tensor {
  const r = a.rows, c = a.cols, eps = 1e-5;
  const norm = new Float64Array(r * c), inv = new Float64Array(r);
  const o = node(r, c, [a, gain, bias], out => {
    const d = new Float64Array(c);
    for (let i = 0; i < r; i++) {
      let md = 0, mdn = 0;
      for (let j = 0; j < c; j++) {
        const g = out.grad[i * c + j];
        bias.grad[j] += g;
        gain.grad[j] += g * norm[i * c + j];
        d[j] = g * gain.data[j];
        md += d[j] / c; mdn += (d[j] * norm[i * c + j]) / c;
      }
      for (let j = 0; j < c; j++) a.grad[i * c + j] += inv[i] * (d[j] - md - norm[i * c + j] * mdn);
    }
  });
  for (let i = 0; i < r; i++) {
    let mean = 0, v = 0;
    for (let j = 0; j < c; j++) mean += a.data[i * c + j] / c;
    for (let j = 0; j < c; j++) v += (a.data[i * c + j] - mean) ** 2 / c;
    inv[i] = 1 / Math.sqrt(v + eps);
    for (let j = 0; j < c; j++) { norm[i * c + j] = (a.data[i * c + j] - mean) * inv[i]; o.data[i * c + j] = norm[i * c + j] * gain.data[j] + bias.data[j]; }
  }
  return o;
}

/**
 * 2-D convolution, stride 1, "same" padding.
 * x: [batch, inC·H·W]; kernels: [outC, inC·K·K]; bias: [1, outC]; result: [batch, outC·H·W].
 */
export function conv2d(x: Tensor, kernels: Tensor, bias: Tensor, inC: number, H: number, W: number, K: number): Tensor {
  assert(x.cols === inC * H * W && kernels.cols === inC * K * K, 'conv2d shape mismatch');
  const B = x.rows, outC = kernels.rows, pad = (K - 1) >> 1, area = H * W;
  const run = (fn: (oi: number, xi: number, ki: number, oc: number) => void) => {
    for (let b = 0; b < B; b++) for (let oc = 0; oc < outC; oc++) for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
      const oi = b * outC * area + oc * area + y * W + xx;
      for (let ic = 0; ic < inC; ic++) for (let ky = 0; ky < K; ky++) {
        const sy = y + ky - pad;
        if (sy < 0 || sy >= H) continue;
        for (let kx = 0; kx < K; kx++) {
          const sx = xx + kx - pad;
          if (sx < 0 || sx >= W) continue;
          fn(oi, b * inC * area + ic * area + sy * W + sx, oc * inC * K * K + ic * K * K + ky * K + kx, oc);
        }
      }
    }
  };
  const o = node(B, outC * area, [x, kernels, bias], out => {
    run((oi, xi, ki) => { const g = out.grad[oi]; x.grad[xi] += g * kernels.data[ki]; kernels.grad[ki] += g * x.data[xi]; });
    for (let i = 0; i < out.grad.length; i++) bias.grad[Math.floor(i / area) % outC] += out.grad[i];
  });
  for (let i = 0; i < o.data.length; i++) o.data[i] = bias.data[Math.floor(i / area) % outC];
  run((oi, xi, ki) => { o.data[oi] += x.data[xi] * kernels.data[ki]; });
  return o;
}

/** 2×2 max pooling with stride 2. x: [batch, C·H·W]. */
export function maxPool2(x: Tensor, C: number, H: number, W: number): Tensor {
  const oh = H >> 1, ow = W >> 1, B = x.rows;
  const arg = new Int32Array(B * C * oh * ow);
  const o = node(B, C * oh * ow, [x], out => { for (let i = 0; i < arg.length; i++) x.grad[arg[i]] += out.grad[i]; });
  let i = 0;
  for (let b = 0; b < B; b++) for (let c = 0; c < C; c++) for (let y = 0; y < oh; y++) for (let xx = 0; xx < ow; xx++, i++) {
    const base = b * C * H * W + c * H * W + 2 * y * W + 2 * xx;
    let best = base;
    for (const off of [1, W, W + 1]) if (x.data[base + off] > x.data[best]) best = base + off;
    arg[i] = best; o.data[i] = x.data[best];
  }
  return o;
}

/** Mean cross-entropy of row-wise softmax(logits) against integer class targets. */
export function crossEntropy(logits: Tensor, targets: ArrayLike<number>): Tensor {
  const r = logits.rows, c = logits.cols;
  assert(targets.length === r, 'target count mismatch');
  const probs = new Float64Array(r * c);
  let loss = 0;
  for (let i = 0; i < r; i++) {
    let m = -Infinity, s = 0;
    for (let j = 0; j < c; j++) m = Math.max(m, logits.data[i * c + j]);
    for (let j = 0; j < c; j++) { const v = Math.exp(logits.data[i * c + j] - m); probs[i * c + j] = v; s += v; }
    for (let j = 0; j < c; j++) probs[i * c + j] /= s;
    loss -= (logits.data[i * c + targets[i]] - m - Math.log(s)) / r;
  }
  const o = node(1, 1, [logits], out => {
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++)
      logits.grad[i * c + j] += (out.grad[0] * (probs[i * c + j] - (j === targets[i] ? 1 : 0))) / r;
  });
  o.data[0] = loss;
  return o;
}

export function mseLoss(pred: Tensor, target: ArrayLike<number>): Tensor {
  const n = pred.data.length;
  const o = node(1, 1, [pred], out => { for (let i = 0; i < n; i++) pred.grad[i] += (out.grad[0] * 2 * (pred.data[i] - target[i])) / n; });
  for (let i = 0; i < n; i++) o.data[0] += (pred.data[i] - target[i]) ** 2 / n;
  return o;
}
