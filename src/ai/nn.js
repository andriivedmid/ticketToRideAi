// Tiny inference runtime for models exported by train/train_nn.py.
//
// The exported JSON is deliberately plain arrays so it can be dropped next to
// index.html and loaded without a bundler. The browser build currently plays
// with the heuristic/MCTS bots; wiring a net in is two lines:
//
//   const model = modelFromJSON(await (await fetch("data/model.json")).text());
//   const brain = nnEvaluator(model);
//   mctsAction(state, { priors: brain.priors, evaluator: brain.value, iterations: 200 });

import { ACTION_COUNT, actionMask } from "../engine/game.js";
import { encodeObservation } from "../engine/encode.js";

export function modelFromJSON(text) {
  return typeof text === "string" ? JSON.parse(text) : text;
}

function linear(x, w, b) {
  const out = new Float32Array(w.length);
  for (let o = 0; o < w.length; o++) {
    const row = w[o];
    let sum = b ? b[o] : 0;
    for (let i = 0; i < row.length; i++) sum += row[i] * x[i];
    out[o] = sum;
  }
  return out;
}

function relu(v) {
  for (let i = 0; i < v.length; i++) if (v[i] < 0) v[i] = 0;
  return v;
}

function softmaxMasked(logits, mask) {
  const out = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (mask[i]) max = Math.max(max, logits[i]);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    if (!mask[i]) continue;
    out[i] = Math.exp(logits[i] - max);
    sum += out[i];
  }
  if (sum > 0) for (let i = 0; i < logits.length; i++) out[i] /= sum;
  return out;
}

/** Raw forward pass. Returns { logits, value, priors(null until masked) }. */
export function forward(model, obs) {
  let x = obs;
  for (const layer of model.layers) x = relu(linear(x, layer.w, layer.b));
  const logits = linear(x, model.policy.w, model.policy.b);
  const value = Math.tanh(linear(x, model.value.w, model.value.b)[0] ?? 0);
  return { logits, value };
}

/** Returns { priors(state, player), value(state, player) } for mctsAction(). */
export function nnEvaluator(model) {
  return {
    priors(state, playerIdx) {
      const { logits } = forward(model, encodeObservation(state, playerIdx));
      const logits32 = logits.length === ACTION_COUNT ? logits : new Float32Array(ACTION_COUNT);
      return softmaxMasked(logits32, actionMask(state));
    },
    value(state, playerIdx) {
      return forward(model, encodeObservation(state, playerIdx)).value;
    },
  };
}
