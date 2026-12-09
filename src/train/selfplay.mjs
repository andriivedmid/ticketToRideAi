#!/usr/bin/env node
// Self-play data generator.
//
//   node src/train/selfplay.mjs --games 50 --players 4 --out data/selfplay.jsonl.gz
//
// Emits gzipped JSONL:
//   line 1            metadata
//   every other line  one decision: base64 float32 observation, base64 uint8
//                     action mask, chosen action index and the final rank reward.
//
// The heuristic policy is only the bootstrap. Swap `chooseAction` below for a
// neural net (see src/ai/nn.js) to generate data from a learned policy.

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { once } from "node:events";

import {
  ACTION_COUNT, actionMask, applyAction, createGame, indexToAction, isTerminal, rewardFor,
} from "../engine/game.js";
import { OBS_SIZE, encodeObservation } from "../engine/encode.js";
import { heuristicAction } from "../ai/heuristic.js";

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const GAMES = Number(arg("games", 20));
const PLAYERS = Math.max(2, Math.min(5, Number(arg("players", 4))));
const EPSILON = Number(arg("epsilon", 0.12));
const SEED = Number(arg("seed", 1)) >>> 0;
const VARIANT = arg("variant", "usa");
const OUT = path.resolve(arg("out", "data/selfplay.jsonl.gz"));

function mulberry32(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

const b64 = (arr) => Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");

fs.mkdirSync(path.dirname(OUT), { recursive: true });
const raw = fs.createWriteStream(OUT);
const gz = zlib.createGzip({ level: 9 });
gz.pipe(raw);
const writable = once(raw, "close");

async function writeLine(obj) {
  if (!gz.write(JSON.stringify(obj) + "\n")) await once(gz, "drain");
}

await writeLine({
  type: "meta",
  version: 1,
  obsSize: OBS_SIZE,
  actionCount: ACTION_COUNT,
  players: PLAYERS,
  variant: VARIANT,
  encoding: "obs=float32 base64, mask=uint8 base64, z=rank reward {-1,0,1}",
  board: "ticket-to-ride-usa",
  created: new Date().toISOString(),
});

let decisions = 0;
let wins = 0;
const totals = [];
const t0 = Date.now();

for (let g = 0; g < GAMES; g++) {
  const seed = (SEED + g * 7919) >>> 0;
  const rng = mulberry32(seed ^ 0x9e3779b9);
  let s = createGame({ numPlayers: PLAYERS, seed, variant: VARIANT });
  const trajectory = [];
  let guard = 0;

  while (!isTerminal(s) && guard++ < 4000) {
    const actor = s.phase === "draft" ? s.draftIdx : s.current;
    const obs = encodeObservation(s, actor);
    const mask = actionMask(s);
    const idx = heuristicAction(s, rng, { epsilon: EPSILON, noise: 0.7 });
    if (idx === null) throw new Error(`no action in phase ${s.phase}`);
    trajectory.push({ obs, mask, action: idx, player: actor, turn: s.turn, phase: s.phase });
    s = applyAction(s, indexToAction(idx));
  }

  if (!isTerminal(s)) throw new Error("game did not terminate");
  const results = s.results;
  const mean = results.reduce((a, r) => a + r.total, 0) / results.length;
  totals.push(...results.map((r) => r.total));
  wins += results.filter((r) => r.total === Math.max(...results.map((x) => x.total))).length;

  for (const d of trajectory) {
    const norm = (results[d.player].total - mean) / 40;
    await writeLine({
      obs: b64(d.obs),
      mask: b64(d.mask),
      action: d.action,
      player: d.player,
      turn: d.turn,
      phase: d.phase,
      z: rewardFor(s, d.player),
      margin: Math.max(-1, Math.min(1, norm)),
    });
    decisions++;
  }

  if ((g + 1) % 5 === 0 || g === GAMES - 1) {
    process.stdout.write(`\r${g + 1}/${GAMES} games · ${decisions} decisions`);
  }
}

gz.end();
await writable;

const size = fs.statSync(OUT).size;
const ms = Date.now() - t0;
console.log(`
wrote ${OUT}`);
console.log(`  ${GAMES} games, ${PLAYERS} players, ${decisions} decisions`);
console.log(`  obs ${OBS_SIZE} floats · ${ACTION_COUNT} actions`);
console.log(`  avg final score ${(totals.reduce((a, b) => a + b, 0) / totals.length).toFixed(1)}`);
console.log(`  ${(size / 1024 / 1024).toFixed(1)} MB · ${(ms / 1000).toFixed(1)}s`);
