// Web Worker entry point: runs self-play games and local training shards.
//
// The page creates this script from an inlined Blob (so it works from
// file://) and talks to it with the messages handled below. Weights and
// samples travel as transferable typed arrays.

import { TinyNet } from "./mlp.js";
import { collectGameSamples, evaluationGame } from "./selfplay-core.js";
import { ACTION_COUNT, createGame } from "../engine/game.js";
import { OBS_SIZE } from "../engine/encode.js";
import { packSamples, unpackSamples } from "./sample-codec.js";

let net = null;

function workerRng(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

self.onmessage = (event) => {
  const msg = event.data;
  try {
    switch (msg.type) {
      case "init": {
        net = new TinyNet(
          msg.obsSize ?? OBS_SIZE,
          msg.actionCount ?? ACTION_COUNT,
          msg.hidden,
          msg.seed ?? 1,
        );
        self.postMessage({ type: "ready", id: msg.id });
        break;
      }

      case "collect": {
        if (!net) throw new Error("worker is not initialised");
        if (msg.weights) net.setWeights(msg.weights);
        const rng = workerRng(msg.seed ?? 1);
        const samples = [];
        const agg = { games: 0, players: 0, scoreSum: 0, draws: 0, claims: [] };
        for (let i = 0; i < msg.games; i++) {
          const seed = (msg.startSeed + i * 7919) >>> 0;
          const state = createGame({
            numPlayers: msg.config.players,
            seed,
            variant: msg.config.variant,
          });
          const result = collectGameSamples(state, {
            net,
            behavior: msg.config.behavior,
            epsilon: msg.config.epsilon,
            rng,
          });
          for (const sample of result.samples) samples.push(sample);
          agg.games += result.stats.games;
          agg.players += result.stats.players;
          agg.scoreSum += result.stats.scoreSum;
          agg.draws += result.stats.draws;
          agg.claims.push(...result.stats.claims);
          self.postMessage({ type: "gameDone", id: msg.id });
        }
        const packed = packSamples(samples);
        const { transfer, ...payload } = packed;
        self.postMessage({ type: "samples", id: msg.id, packed: payload, stats: agg }, transfer);
        break;
      }

      case "grad": {
        if (!net) throw new Error("worker is not initialised");
        if (msg.weights) net.setWeights(msg.weights);
        net.zeroGrad();
        const samples = unpackSamples(msg.packed);
        let lossP = 0;
        let lossV = 0;
        let correct = 0;
        for (const d of samples) {
          const r = net.accumulate(d.obs, d.mask, d.target ?? d.action, d.z);
          lossP += r.lossP;
          lossV += r.lossV;
          correct += r.correct;
        }
        const gradients = net.getGradients();
        const n = Math.max(1, samples.length);
        self.postMessage({
          type: "grad",
          id: msg.id,
          gradients,
          samples: samples.length,
          lossP: lossP / n,
          lossV: lossV / n,
          accuracy: correct / n,
        }, [gradients.buffer]);
        break;
      }

      case "evaluate": {
        if (!net) throw new Error("worker is not initialised");
        if (msg.weights) net.setWeights(msg.weights);
        const rng = workerRng(msg.seed ?? 1);
        let wins = 0;
        let score = 0;
        let played = 0;
        for (let i = 0; i < msg.games; i++) {
          const index = msg.startIndex + i;
          const netSeat = index % msg.config.numPlayers;
          const result = evaluationGame({
            variant: msg.config.variant,
            numPlayers: msg.config.numPlayers,
            net,
            netSeat,
            opponentEpsilon: msg.config.opponentEpsilon,
            rng,
            seed: (msg.seedBase + index * 7919) >>> 0,
          });
          if (result.won) wins++;
          score += result.total;
          played++;
        }
        self.postMessage({ type: "evaluated", id: msg.id, wins, games: played, score });
        break;
      }

      default:
        throw new Error(`unknown worker message ${msg.type}`);
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg.id,
      message: err?.message ?? String(err),
      stack: err?.stack,
    });
  }
};
