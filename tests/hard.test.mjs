import test from "node:test";
import assert from "node:assert/strict";

import { ACTION_COUNT, actionMask, applyAction, createGame } from "../src/engine/game.js";
import { OBS_SIZE } from "../src/engine/encode.js";
import { TinyNet } from "../src/train/mlp.js";
import { createNeuralMcts } from "../src/ai/hard.js";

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

test("a trained model can drive the hard-mode search", () => {
  const net = new TinyNet(OBS_SIZE, ACTION_COUNT, 16, 5);
  const model = net.toJSON();
  const policy = createNeuralMcts(model, { iterations: 4, maxRollout: 8 });

  let s = createGame({ numPlayers: 2, seed: 7, variant: "usa" });
  while (s.phase === "draft") {
    s = applyAction(s, { type: "keep", mask: (1 << s.rules.keepMin) - 1 });
  }

  const idx = policy(s, rngFactory(3));
  assert.ok(Number.isInteger(idx) && idx >= 0);
  assert.equal(actionMask(s)[idx], 1, "the neural hard AI returns a legal action");
});

test("hard mode rejects models built for a different observation or action space", () => {
  const model = new TinyNet(OBS_SIZE, ACTION_COUNT, 8, 1).toJSON();
  assert.throws(
    () => createNeuralMcts({ ...model, obsSize: 10 }),
    /expects 10 observations/,
  );
  assert.throws(
    () => createNeuralMcts({ ...model, actionCount: 3 }),
    /actions/,
  );
});
