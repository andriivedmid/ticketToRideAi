import test from "node:test";
import assert from "node:assert/strict";

import { TinyNet } from "../src/train/mlp.js";
import { forward as nnForward } from "../src/ai/nn.js";

function rngFactory(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

test("TinyNet learns a tiny policy and value mapping", () => {
  const net = new TinyNet(3, 3, 8, 2);
  const data = [
    { obs: [1, 0, 0], action: 0, z: 1 },
    { obs: [0, 1, 0], action: 1, z: -1 },
    { obs: [0, 0, 1], action: 2, z: 1 },
  ];
  const mask = new Uint8Array([1, 1, 1]);

  for (let step = 0; step < 300; step++) {
    net.zeroGrad();
    for (const d of data) {
      net.accumulate(new Float32Array(d.obs), mask, d.action, d.z, 0.5);
    }
    net.step(0.01, 1 / data.length);
  }

  for (const d of data) {
    const pred = net.predict(new Float32Array(d.obs), mask);
    assert.equal(pred.action, d.action);
    assert.ok(Number.isFinite(pred.value));
    assert.ok(Math.abs(pred.value - d.z) < 0.5, `value ${pred.value} should approach ${d.z}`);
  }
});

test("TinyNet serializes in the format understood by src/ai/nn.js", () => {
  const net = new TinyNet(5, 4, 6, 9);
  const json = net.toJSON();
  assert.equal(json.format, "ttr-policy-value-mlp-v1");
  assert.equal(json.obsSize, 5);
  assert.equal(json.actionCount, 4);
  assert.equal(json.hidden, 6);
  assert.equal(json.layers.length, 1);
  assert.equal(json.layers[0].w.length, 6);
  assert.equal(json.layers[0].w[0].length, 5);
  assert.equal(json.layers[0].b.length, 6);
  assert.equal(json.policy.w.length, 4);
  assert.equal(json.policy.w[0].length, 6);
  assert.equal(json.policy.b.length, 4);
  assert.deepEqual(json.value.w.length, 1);
  assert.equal(json.value.w[0].length, 6);
});

test("masked policy never assigns probability to illegal actions", () => {
  const net = new TinyNet(4, 5, 7, 3);
  const mask = new Uint8Array([0, 1, 0, 1, 0]);
  net.forward(new Float32Array([0.2, -0.4, 1.3, 0.1]), mask);
  assert.equal(net.probs[0], 0);
  assert.equal(net.probs[2], 0);
  assert.equal(net.probs[4], 0);
  assert.ok(Math.abs(net.probs[1] + net.probs[3] - 1) < 1e-5);
});

test("exported weights run through the inference runtime", () => {
  const net = new TinyNet(5, 4, 6, 12);
  const obs = new Float32Array([0.2, -0.3, 0.5, 0.1, 0.7]);
  const mask = new Uint8Array([1, 1, 1, 1]);
  const value = net.forward(obs, mask);
  const json = net.toJSON();
  const out = nnForward(json, obs);

  assert.ok(Math.abs(out.value - value) < 1e-4);
  for (let i = 0; i < 4; i++) {
    assert.ok(Math.abs(out.logits[i] - net.logits[i]) < 1e-3);
  }
});

test("fromJSON restores weights and predictions", () => {
  const net = new TinyNet(6, 5, 9, 33);
  const json = net.toJSON();
  const copy = TinyNet.fromJSON(json);
  const obs = new Float32Array([0.1, 0.2, -0.3, 0.4, 0, 0.6]);
  const mask = new Uint8Array([1, 1, 1, 1, 1]);
  const v1 = net.forward(obs, mask);
  const v2 = copy.forward(obs, mask);
  assert.ok(Math.abs(v1 - v2) < 1e-4);
  for (let i = 0; i < 5; i++) {
    assert.ok(Math.abs(net.logits[i] - copy.logits[i]) < 1e-3);
  }
  assert.throws(() => TinyNet.fromJSON({ format: "nope" }), /Not a Ticket/);
});

test("flat weights export and import between replicas", () => {
  const a = new TinyNet(4, 3, 5, 1);
  const b = new TinyNet(4, 3, 5, 2);
  const flat = a.getWeights();
  assert.equal(flat.length, a.weightSize);
  assert.equal(flat.length, 4 * 5 + 5 + 3 * 5 + 3 + 5 + 1);

  b.setWeights(flat);
  const obs = new Float32Array([0.1, -0.2, 0.3, 0.4]);
  const mask = new Uint8Array([1, 1, 1]);
  const va = a.forward(obs, mask);
  const vb = b.forward(obs, mask);
  assert.ok(Math.abs(va - vb) < 1e-5);
  assert.deepEqual(Array.from(b.getWeights()), Array.from(flat));
});
