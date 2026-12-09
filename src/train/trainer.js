// Browser/Node self-play training loop: play games, train the MLP on the
// decisions, evaluate against the heuristic, repeat.

import { ACTION_COUNT } from "../engine/game.js";
import { OBS_SIZE } from "../engine/encode.js";
import { createGame } from "../engine/game.js";
import { ROUTES } from "../engine/map.js";
import { TinyNet } from "./mlp.js";
import {
  collectGameSamples, emptySelfPlayStats, evaluateNet, mergeSelfPlayStats, shuffleInPlace,
} from "./selfplay-core.js";

export const TRAINER_DEFAULTS = {
  variant: "usa",
  players: 2,
  gamesPerGen: 24,
  generations: 5,
  epochs: 5,
  hidden: 96,
  lr: 0.0015,
  batch: 32,
  epsilon: 0.12,
  evalGames: 24,
  evalEpsilon: 0.1,
  behavior: "auto",
  seed: 1234,
};

function trainerRng(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export class SelfPlayTrainer {
  constructor(config = {}, hooks = {}) {
    this.config = { ...TRAINER_DEFAULTS, ...config };
    this.hooks = hooks;
    this.rng = trainerRng(this.config.seed ?? 1);
    if (this.config.initialModel) {
      this.net = TinyNet.fromJSON(this.config.initialModel);
      if (this.net.obsSize !== OBS_SIZE || this.net.actionCount !== ACTION_COUNT) {
        throw new Error(
          `Saved model expects ${this.net.obsSize} observations / ${this.net.actionCount} actions; `
          + `this build uses ${OBS_SIZE} / ${ACTION_COUNT}`,
        );
      }
      this.config.hidden = this.net.hidden;
    } else {
      this.net = new TinyNet(OBS_SIZE, ACTION_COUNT, this.config.hidden, this.config.seed ?? 1);
    }
    this.bestNet = null;
    this.best = null;
    this.history = [];
    this.running = false;
    this.paused = false;
    this.stopped = false;
    this.epochStats = null;
  }

  pause() {
    if (this.running) this.paused = true;
  }

  resume() {
    this.paused = false;
  }

  stop() {
    this.stopped = true;
    this.paused = false;
  }

  async waitIfPaused() {
    while (this.paused && !this.stopped) await sleep(120);
  }

  tick() {
    return sleep(0);
  }

  behaviorFor(generation) {
    const b = this.config.behavior;
    if (b !== "auto") return b;
    return generation === 1 ? "heuristic" : "mixed";
  }

  async run() {
    if (this.running) return;
    this.running = true;
    this.paused = false;
    this.stopped = false;
    this.history = [];
    this.bestNet = null;
    this.best = null;
    this.selfPlay = emptySelfPlayStats(ROUTES.length);
    const baseGeneration = Math.max(0, Math.floor(this.config.startGeneration ?? 0));
    this.generationsTrained = baseGeneration;
    const t0 = Date.now();
    const cfg = this.config;
    const H = this.hooks;
    let wasStopped = false;

    try {
      for (let runGeneration = 1; runGeneration <= cfg.generations; runGeneration++) {
        const gen = baseGeneration + runGeneration;
        if (this.stopped) { wasStopped = true; break; }

        const behavior = this.behaviorFor(runGeneration);
        H.onStatus?.(`Generation ${gen} · self-play (${behavior})`);
        H.onLog?.(`Generation ${gen} — ${cfg.gamesPerGen} self-play games · behavior ${behavior}`);

        const samples = [];
        let genScoreSum = 0;
        let genPlayers = 0;
        for (let g = 1; g <= cfg.gamesPerGen; g++) {
          await this.waitIfPaused();
          if (this.stopped) { wasStopped = true; break; }
          const seed = (cfg.seed + gen * 100003 + g * 7919) >>> 0;
          const s = createGame({ numPlayers: cfg.players, seed, variant: cfg.variant });
          const { samples: collected, stats } = collectGameSamples(s, {
            net: this.net,
            behavior,
            epsilon: cfg.epsilon,
            rng: this.rng,
          });
          samples.push(...collected);
          mergeSelfPlayStats(this.selfPlay, stats);
          genScoreSum += stats.scoreSum;
          genPlayers += stats.players;
          H.onProgress?.({
            phase: "self-play",
            generation: gen,
            games: cfg.gamesPerGen,
            game: g,
            samples: samples.length,
            elapsed: Date.now() - t0,
          });
          await this.tick();
        }
        if (wasStopped) break;
        if (!samples.length) throw new Error("self-play produced no decisions");

        // ---- train ----
        const batchSize = cfg.batch;
        let lastLossP = 0;
        let lastLossV = 0;
        let lastAcc = 0;
        for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
          shuffleInPlace(samples, this.rng);
          const batches = Math.ceil(samples.length / batchSize);
          let sumP = 0;
          let sumV = 0;
          let correct = 0;
          let seen = 0;

          H.onStatus?.(`Generation ${gen} · training epoch ${epoch}/${cfg.epochs}`);
          for (let b = 0; b < batches; b++) {
            await this.waitIfPaused();
            if (this.stopped) { wasStopped = true; break; }
            const start = b * batchSize;
            const end = Math.min(start + batchSize, samples.length);
            this.net.zeroGrad();
            for (let i = start; i < end; i++) {
              const d = samples[i];
              const r = this.net.accumulate(d.obs, d.mask, d.target ?? d.action, d.z);
              sumP += r.lossP;
              sumV += r.lossV;
              correct += r.correct;
              seen++;
            }
            this.net.step(cfg.lr, 1 / Math.max(1, end - start));
            lastLossP = sumP / Math.max(1, seen);
            lastLossV = sumV / Math.max(1, seen);
            lastAcc = correct / Math.max(1, seen);
            H.onProgress?.({
              phase: "train",
              generation: gen,
              epoch,
              epochs: cfg.epochs,
              batch: b + 1,
              batches,
              lossP: lastLossP,
              lossV: lastLossV,
              accuracy: lastAcc,
              elapsed: Date.now() - t0,
            });
            await this.tick();
          }
          if (wasStopped) break;
        }
        if (wasStopped) break;
        this.epochStats = { lossP: lastLossP, lossV: lastLossV, accuracy: lastAcc };

        // ---- evaluate ----
        H.onStatus?.(`Generation ${gen} · evaluating vs heuristic`);
        const evalResult = evaluateNet(this.net, {
          variant: cfg.variant,
          numPlayers: cfg.players,
          games: cfg.evalGames,
          opponentEpsilon: cfg.evalEpsilon ?? 0.1,
          rng: this.rng,
        });
        await this.tick();
        if (wasStopped) break;

        const summary = {
          generation: gen,
          runGeneration,
          behavior,
          samples: samples.length,
          lossP: lastLossP,
          lossV: lastLossV,
          accuracy: lastAcc,
          winRate: evalResult.winRate,
          avgScore: evalResult.avgScore,
          evalGames: evalResult.games,
          elapsed: Date.now() - t0,
          selfPlay: {
            games: this.selfPlay.games,
            players: this.selfPlay.players,
            scoreSum: this.selfPlay.scoreSum,
            avgScore: this.selfPlay.players ? this.selfPlay.scoreSum / this.selfPlay.players : 0,
            draws: this.selfPlay.draws,
            routeCounts: this.selfPlay.routeCounts.slice(),
          },
          selfPlayGeneration: {
            games: cfg.gamesPerGen,
            avgScore: genPlayers ? genScoreSum / genPlayers : 0,
          },
        };
        this.generationsTrained = gen;
        this.history.push(summary);
        H.onGeneration?.(summary);
        H.onLog?.(
          `Generation ${gen} — policy ${lastLossP.toFixed(3)} · value ${lastLossV.toFixed(3)}`
          + ` · acc ${(lastAcc * 100).toFixed(0)}% · vs heuristic ${(evalResult.winRate * 100).toFixed(0)}%`,
        );

        if (!this.bestNet
          || summary.winRate > this.best.winRate
          || (summary.winRate === this.best.winRate && summary.lossP < this.best.lossP)) {
          this.bestNet = this.net.clone();
          this.best = { ...summary };
        }
      }
    } catch (err) {
      H.onError?.(err);
    } finally {
      const stopped = this.stopped || wasStopped;
      this.running = false;
      this.paused = false;
      this.stopped = false;
      const decorate = (net) => {
        const m = net.toJSON();
        m.variant = cfg.variant;
        m.players = cfg.players;
        m.generations = this.generationsTrained;
        return m;
      };
      const model = decorate(this.bestNet ?? this.net);
      const finalModel = decorate(this.net);
      H.onStatus?.(stopped ? "Stopped" : "Finished");
      H.onDone?.({
        stopped,
        model,
        finalModel,
        best: this.best,
        history: this.history,
        elapsed: Date.now() - t0,
        generationsTrained: this.generationsTrained,
      });
    }
  }
}
