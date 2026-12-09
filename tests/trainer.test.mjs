import test from "node:test";
import assert from "node:assert/strict";

import { ACTION_COUNT, createGame, ensureProgress } from "../src/engine/game.js";
import { OBS_SIZE } from "../src/engine/encode.js";
import {
  collectGameSamples, emptySelfPlayStats, evaluateNet, mergeSelfPlayStats,
} from "../src/train/selfplay-core.js";
import { SelfPlayTrainer } from "../src/train/trainer.js";
import { TinyNet } from "../src/train/mlp.js";
import { ROUTES } from "../src/engine/map.js";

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

test("self-play collection produces legal decisions and rewards", () => {
  const rng = rngFactory(17);
  const s = createGame({ numPlayers: 2, seed: 17, variant: "usa" });
  const { samples, state, stats } = collectGameSamples(s, { behavior: "heuristic", epsilon: 0.2, rng });

  assert.ok(samples.length > 20);
  assert.equal(state.phase, "gameover");
  assert.equal(stats.games, 1);
  assert.equal(stats.players, 2);
  assert.ok(stats.draws > 0, "players draw cards during a game");
  assert.ok(stats.scoreSum !== 0);
  assert.ok(stats.claims.length > 0, "some routes are claimed");

  const agg = emptySelfPlayStats(ROUTES.length);
  mergeSelfPlayStats(agg, stats);
  assert.equal(agg.games, 1);
  assert.equal(agg.players, 2);
  assert.equal(agg.draws, stats.draws);
  assert.equal(agg.scoreSum, stats.scoreSum);
  assert.ok(agg.routeCounts.some((n) => n > 0));
  for (const d of samples) {
    assert.equal(d.obs.length, OBS_SIZE);
    assert.equal(d.mask.length, ACTION_COUNT);
    assert.equal(d.mask[d.target], 1, "expert target must be a legal action");
    assert.ok(d.z === -1 || d.z === 0 || d.z === 1);
    assert.ok(Number.isFinite(d.margin));
  }
});

test("a short training run completes and yields a usable model", async () => {
  const trainer = new SelfPlayTrainer({
    variant: "usa",
    players: 2,
    gamesPerGen: 1,
    generations: 1,
    epochs: 1,
    hidden: 16,
    batch: 8,
    evalGames: 2,
    seed: 3,
  }, {});

  await trainer.run();

  assert.equal(trainer.history.length, 1);
  const stats = trainer.history[0];
  assert.ok(Number.isFinite(stats.lossP));
  assert.ok(Number.isFinite(stats.lossV));
  assert.ok(stats.accuracy >= 0 && stats.accuracy <= 1);
  assert.ok(stats.winRate >= 0 && stats.winRate <= 1);

  const model = (trainer.bestNet ?? trainer.net).toJSON();
  assert.equal(model.obsSize, OBS_SIZE);
  assert.equal(model.actionCount, ACTION_COUNT);
  assert.equal(model.hidden, 16);
  assert.ok(model.layers[0].w.length === 16);
});

test("evaluateNet rotates seats and reports a valid rate", () => {
  const net = new TinyNet(OBS_SIZE, ACTION_COUNT, 16, 4);
  const r = evaluateNet(net, { variant: "usa", numPlayers: 2, games: 2, rng: rngFactory(1) });
  assert.equal(r.games, 2);
  assert.ok(r.winRate >= 0 && r.winRate <= 1);
  assert.ok(Number.isFinite(r.avgScore));
});

test("a state with no legal actions auto-ends the turn instead of hanging", () => {
  const s = createGame({ numPlayers: 2, seed: 5, variant: "usa" });
  // Force the current player into a draw turn with nothing to draw.
  s.phase = "drawing";
  s.drawn = 1;
  s.deck = [];
  s.discard = [];
  s.faceUp = [];
  const before = s.current;
  ensureProgress(s);
  assert.notEqual(s.current, before);
  assert.equal(s.phase, "main");
});

test("a trainer can start from a saved default model", () => {
  const source = new TinyNet(OBS_SIZE, ACTION_COUNT, 16, 41);
  const model = source.toJSON();
  const trainer = new SelfPlayTrainer({
    initialModel: model,
    hidden: 999,
    gamesPerGen: 1,
    generations: 1,
    epochs: 1,
    evalGames: 2,
    seed: 9,
  }, {});

  assert.equal(trainer.net.hidden, 16);
  assert.equal(trainer.config.hidden, 16);

  const obs = new Float32Array(OBS_SIZE);
  const mask = new Uint8Array(ACTION_COUNT);
  mask[0] = 1;
  const a = source.forward(obs, mask);
  const b = trainer.net.forward(obs, mask);
  assert.ok(Math.abs(a - b) < 1e-4, "loaded weights should match the saved model");
});

test("generation counts continue across training runs", async () => {
  let done = null;
  const trainer = new SelfPlayTrainer({
    startGeneration: 10,
    gamesPerGen: 1,
    generations: 2,
    epochs: 1,
    hidden: 16,
    batch: 8,
    evalGames: 2,
    seed: 3,
  }, {
    onDone: (result) => { done = result; },
  });

  await trainer.run();

  assert.equal(trainer.history.length, 2);
  assert.equal(trainer.history[0].generation, 11);
  assert.equal(trainer.history[0].runGeneration, 1);
  assert.equal(trainer.history[0].behavior, "heuristic", "auto starts each run with heuristic self-play");
  assert.ok(Number.isFinite(trainer.history[0].selfPlayGeneration.avgScore));
  assert.equal(trainer.history[1].generation, 12);
  assert.equal(trainer.generationsTrained, 12);
  assert.equal(done.generationsTrained, 12);
  assert.equal(done.model.generations, 12);
  assert.equal(done.finalModel.generations, 12);
});
