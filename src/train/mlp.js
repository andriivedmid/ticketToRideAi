// A deliberately small policy/value network with manual backprop and Adam.
//
// Kept dependency-free so it can train in the browser and in Node. The export
// format matches src/ai/nn.js, so a model trained here can be played later.

function mlpRng(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

export class TinyNet {
  constructor(obsSize, actionCount, hidden, seed = 1) {
    this.obsSize = obsSize;
    this.actionCount = actionCount;
    this.hidden = hidden;
    this.rng = mlpRng(seed);

    this.W1 = new Float32Array(hidden * obsSize);
    this.b1 = new Float32Array(hidden);
    this.Wp = new Float32Array(actionCount * hidden);
    this.bp = new Float32Array(actionCount);
    this.Wv = new Float32Array(hidden);
    this.bv = new Float32Array(1);

    const scale1 = Math.sqrt(2 / obsSize);
    for (let i = 0; i < this.W1.length; i++) this.W1[i] = (this.rng() * 2 - 1) * scale1;
    const scaleP = Math.sqrt(1 / hidden);
    for (let i = 0; i < this.Wp.length; i++) this.Wp[i] = (this.rng() * 2 - 1) * scaleP;
    for (let i = 0; i < this.b1.length; i++) this.b1[i] = 0.01;
    for (let i = 0; i < this.Wv.length; i++) this.Wv[i] = (this.rng() * 2 - 1) * scaleP;

    this.h = new Float32Array(hidden);
    this.logits = new Float32Array(actionCount);
    this.probs = new Float32Array(actionCount);
    this.dLogits = new Float32Array(actionCount);
    this.dh = new Float32Array(hidden);
    this.value = 0;

    this.params = [this.W1, this.b1, this.Wp, this.bp, this.Wv, this.bv];
    this.grads = this.params.map((p) => new Float32Array(p.length));
    this.m = this.params.map((p) => new Float32Array(p.length));
    this.v = this.params.map((p) => new Float32Array(p.length));
    this.t = 0;
  }

  get paramCount() {
    return this.params.reduce((a, p) => a + p.length, 0);
  }

  get weightSize() {
    return this.paramCount;
  }

  getWeights() {
    const out = new Float32Array(this.weightSize);
    let offset = 0;
    for (const p of this.params) {
      out.set(p, offset);
      offset += p.length;
    }
    return out;
  }

  setWeights(flat) {
    if (!flat || flat.length !== this.weightSize) {
      throw new Error(`weights must have ${this.weightSize} values`);
    }
    let offset = 0;
    for (const p of this.params) {
      p.set(flat.subarray(offset, offset + p.length));
      offset += p.length;
    }
  }

  forward(obs, mask) {
    const { hidden: H, obsSize: O, actionCount: A } = this;
    const h = this.h;
    const W1 = this.W1;
    for (let j = 0; j < H; j++) {
      let sum = this.b1[j];
      const base = j * O;
      for (let i = 0; i < O; i++) {
        const x = obs[i];
        if (x !== 0) sum += W1[base + i] * x;
      }
      h[j] = sum > 0 ? sum : 0;
    }

    const logits = this.logits;
    for (let a = 0; a < A; a++) {
      let sum = this.bp[a];
      const base = a * H;
      for (let j = 0; j < H; j++) sum += this.Wp[base + j] * h[j];
      logits[a] = sum;
    }

    const probs = this.probs;
    let max = -Infinity;
    for (let a = 0; a < A; a++) {
      if (mask[a] && logits[a] > max) max = logits[a];
    }
    let sum = 0;
    if (max > -Infinity) {
      for (let a = 0; a < A; a++) {
        if (!mask[a]) { probs[a] = 0; continue; }
        const e = Math.exp(logits[a] - max);
        probs[a] = e;
        sum += e;
      }
    } else {
      probs.fill(0);
    }
    if (sum > 0) {
      for (let a = 0; a < A; a++) probs[a] /= sum;
    }

    let raw = this.bv[0];
    for (let j = 0; j < H; j++) raw += this.Wv[j] * h[j];
    this.value = Math.tanh(raw);
    return this.value;
  }

  predict(obs, mask) {
    this.forward(obs, mask);
    let best = -1;
    let bestP = -Infinity;
    for (let a = 0; a < this.actionCount; a++) {
      if (mask[a] && this.probs[a] > bestP) { bestP = this.probs[a]; best = a; }
    }
    return { action: best, value: this.value, probs: this.probs };
  }

  zeroGrad() {
    for (const g of this.grads) g.fill(0);
  }

  /** Accumulate gradients for one decision. Returns losses and accuracy flag. */
  accumulate(obs, mask, action, z, valueWeight = 0.5) {
    const { hidden: H, obsSize: O, actionCount: A } = this;
    const v = this.forward(obs, mask);
    if (!mask[action] || this.probs[action] <= 0) {
      return { lossP: 0, lossV: 0, correct: 0 };
    }

    const probs = this.probs;
    const dLogits = this.dLogits;
    let correct = 1;
    for (let a = 0; a < A; a++) {
      dLogits[a] = probs[a] - (a === action ? 1 : 0);
      if (probs[a] > probs[action]) correct = 0;
    }
    const lossP = -Math.log(Math.max(probs[action], 1e-9));
    const lossV = (v - z) * (v - z);
    const dv = valueWeight * 2 * (v - z) * (1 - v * v);

    const gWp = this.grads[2];
    const gbp = this.grads[3];
    const gWv = this.grads[4];
    const gbv = this.grads[5];

    for (let a = 0; a < A; a++) {
      const d = dLogits[a];
      if (d === 0) continue;
      gbp[a] += d;
      const base = a * H;
      for (let j = 0; j < H; j++) gWp[base + j] += d * this.h[j];
    }

    gbv[0] += dv;
    for (let j = 0; j < H; j++) gWv[j] += dv * this.h[j];

    const dh = this.dh;
    for (let j = 0; j < H; j++) {
      if (this.h[j] <= 0) { dh[j] = 0; continue; }
      let s = this.Wv[j] * dv;
      for (let a = 0; a < A; a++) {
        const d = dLogits[a];
        if (d !== 0) s += this.Wp[a * H + j] * d;
      }
      dh[j] = s;
    }

    const gW1 = this.grads[0];
    const gb1 = this.grads[1];
    for (let j = 0; j < H; j++) {
      const d = dh[j];
      if (d === 0) continue;
      gb1[j] += d;
      const base = j * O;
      for (let i = 0; i < O; i++) {
        const x = obs[i];
        if (x !== 0) gW1[base + i] += d * x;
      }
    }

    return { lossP, lossV, correct };
  }

  /** Adam update. Call once per mini-batch with scale = 1/batchSize. */
  getGradients() {
    const out = new Float32Array(this.weightSize);
    let offset = 0;
    for (const g of this.grads) {
      out.set(g, offset);
      offset += g.length;
    }
    return out;
  }

  setGradients(flat) {
    if (!flat || flat.length !== this.weightSize) {
      throw new Error(`gradients must have ${this.weightSize} values`);
    }
    let offset = 0;
    for (const g of this.grads) {
      g.set(flat.subarray(offset, offset + g.length));
      offset += g.length;
    }
  }

  step(lr, scale = 1) {
    this.t++;
    const bc1 = 1 - Math.pow(0.9, this.t);
    const bc2 = 1 - Math.pow(0.999, this.t);
    for (let k = 0; k < this.params.length; k++) {
      const p = this.params[k];
      const g = this.grads[k];
      const m = this.m[k];
      const v = this.v[k];
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * scale;
        const mi = (m[i] = 0.9 * m[i] + 0.1 * gi);
        const vi = (v[i] = 0.999 * v[i] + 0.001 * gi * gi);
        p[i] -= lr * (mi / bc1) / (Math.sqrt(vi / bc2) + 1e-8);
      }
      g.fill(0);
    }
  }

  toJSON({ round = 5 } = {}) {
    const rows = (arr, n, m) => {
      const out = new Array(n);
      const f = round == null ? null : 10 ** round;
      for (let i = 0; i < n; i++) {
        const row = Array.from(arr.subarray(i * m, (i + 1) * m));
        out[i] = f ? row.map((x) => Math.round(x * f) / f) : row;
      }
      return out;
    };
    return {
      format: "ttr-policy-value-mlp-v1",
      obsSize: this.obsSize,
      actionCount: this.actionCount,
      hidden: this.hidden,
      layers: [{ w: rows(this.W1, this.hidden, this.obsSize), b: Array.from(this.b1) }],
      policy: { w: rows(this.Wp, this.actionCount, this.hidden), b: Array.from(this.bp) },
      value: { w: [Array.from(this.Wv)], b: [this.bv[0]] },
    };
  }

  static fromJSON(json) {
    if (!json || json.format !== "ttr-policy-value-mlp-v1") {
      throw new Error("Not a Ticket to Ride policy/value model");
    }
    const { obsSize, actionCount, hidden } = json;
    if (!Number.isInteger(obsSize) || !Number.isInteger(actionCount) || !Number.isInteger(hidden)) {
      throw new Error("Model is missing its tensor dimensions");
    }
    if (!json.layers || json.layers.length !== 1) {
      throw new Error("This runtime expects a one-hidden-layer model");
    }

    const net = new TinyNet(obsSize, actionCount, hidden, 1);
    const fill = (dest, rows, rowCount, colCount) => {
      if (!Array.isArray(rows) || rows.length !== rowCount) {
        throw new Error("Model tensor has the wrong number of rows");
      }
      let k = 0;
      for (const row of rows) {
        if (Array.isArray(row)) {
          if (colCount === 1 && row.length !== colCount) {
            throw new Error("Model bias has the wrong shape");
          }
          if (row.length !== colCount) throw new Error("Model weight row has the wrong length");
          for (const v of row) dest[k++] = v;
        } else {
          if (colCount !== 1) throw new Error("Model matrix has the wrong rank");
          dest[k++] = row;
        }
      }
      if (k !== dest.length) throw new Error("Model tensor has the wrong size");
    };

    fill(net.W1, json.layers[0].w, hidden, obsSize);
    fill(net.b1, json.layers[0].b, hidden, 1);
    fill(net.Wp, json.policy?.w, actionCount, hidden);
    fill(net.bp, json.policy?.b, actionCount, 1);
    fill(net.Wv, json.value?.w, 1, hidden);
    fill(net.bv, json.value?.b, 1, 1);
    return net;
  }

  clone() {
    const copy = new TinyNet(this.obsSize, this.actionCount, this.hidden, 1);
    this.params.forEach((p, i) => copy.params[i].set(p));
    copy.t = this.t;
    return copy;
  }
}
