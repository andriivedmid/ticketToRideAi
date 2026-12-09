import test from "node:test";
import assert from "node:assert/strict";

import { OBS_SIZE } from "../src/engine/encode.js";
import { ACTION_COUNT } from "../src/engine/game.js";
import {
  concatPacked, packSamples, shufflePacked, takePacked, unpackSamples,
} from "../src/train/sample-codec.js";

function makeSamples(n, base = 0) {
  const out = [];
  for (let i = 0; i < n; i++) {
    const id = base + i;
    const obs = new Float32Array(OBS_SIZE);
    obs[0] = id;
    obs[1] = id;
    obs[OBS_SIZE - 1] = id * 2;
    const mask = new Uint8Array(ACTION_COUNT);
    mask[id % ACTION_COUNT] = 1;
    out.push({ obs, mask, action: id % ACTION_COUNT, target: (id + 1) % ACTION_COUNT, z: id % 2 ? 1 : -1 });
  }
  return out;
}

test("packed samples round-trip decisions", () => {
  const samples = makeSamples(7);
  const packed = packSamples(samples);
  assert.equal(packed.n, 7);
  assert.equal(packed.transfer.length, 5);

  const restored = unpackSamples(packed);
  for (let i = 0; i < samples.length; i++) {
    assert.equal(restored[i].obs[0], i);
    assert.equal(restored[i].obs[OBS_SIZE - 1], i * 2);
    assert.equal(restored[i].action, samples[i].action);
    assert.equal(restored[i].target, samples[i].target);
    assert.equal(restored[i].z, samples[i].z);
    assert.equal(restored[i].mask[samples[i].mask.indexOf(1)], 1);
  }
});

test("concat and take preserve sample data", () => {
  const a = packSamples(makeSamples(4));
  const b = packSamples(makeSamples(5, 4));
  const all = concatPacked([a, b]);
  assert.equal(all.n, 9);

  const part = takePacked(all, 2, 3);
  assert.equal(part.n, 3);
  assert.equal(part.obs[0], 2);
  assert.equal(part.obs[OBS_SIZE], 3);
  assert.equal(part.obs[2 * OBS_SIZE], 4);

  const shuffled = shufflePacked(all, (() => {
    let t = 1;
    return () => {
      t = (t * 1664525 + 1013904223) >>> 0;
      return t / 4294967296;
    };
  })());
  assert.equal(shuffled.n, 9);
  const seen = new Set();
  for (let i = 0; i < shuffled.n; i++) seen.add(shuffled.obs[i * OBS_SIZE + 1]);
  assert.equal(seen.size, 9, "all samples survive the shuffle");
});

test("empty packs are safe", () => {
  const empty = concatPacked([]);
  assert.equal(empty.n, 0);
  assert.equal(unpackSamples(empty).length, 0);
  assert.equal(takePacked(empty, 0, 5).n, 0);
});
