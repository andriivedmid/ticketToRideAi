// Data-parallel trainer: self-play games and gradient work are spread over
// web workers, one per CPU core. Every epoch each worker trains on a shard of
// the current sample set; the main thread averages the resulting weights
// (synchronous local-epoch averaging) and evaluates the averaged model.

import { ACTION_COUNT } from "../engine/game.js";
import { OBS_SIZE } from "../engine/encode.js";
import { ROUTES } from "../engine/map.js";
import { TinyNet } from "./mlp.js";
import { TRAINER_DEFAULTS } from "./trainer.js";
import { emptySelfPlayStats, evaluateNet, mergeSelfPlayStats } from "./selfplay-core.js";
import {
  concatPacked, packedPayload, shufflePacked, takePacked,
} from "./sample-codec.js";

function parallelRng(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function splitCounts(total, parts) {
  const base = Math.floor(total / parts);
  const rem = total % parts;
  return Array.from({ length: parts }, (_, i) => base + (i < rem ? 1 : 0));
}

const parallelSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Evaluate the averaged model on a spread-out subset of the current data.
// Worker-local losses are computed before averaging, so this is the honest
// global metric shown in the dashboard.
function validationStats(net, packed, maxSamples = 512) {
  const n = Math.min(maxSamples, packed.n);
  if (!n) return { lossP: 0, lossV: 0, accuracy: 0 };
  let lossP = 0;
  let lossV = 0;
  let correct = 0;
  for (let k = 0; k < n; k++) {
    const i = Math.floor((k * packed.n) / n);
    const off = i * OBS_SIZE;
    const r = net.accumulate(
      packed.obs.subarray(off, off + OBS_SIZE),
      packed.masks.subarray(i * ACTION_COUNT, (i + 1) * ACTION_COUNT),
      packed.targets[i],
      packed.zs[i],
    );
    lossP += r.lossP;
    lossV += r.lossV;
    correct += r.correct;
  }
  return { lossP: lossP / n, lossV: lossV / n, accuracy: correct / n };
}

export class ParallelTrainer {
  constructor(config = {}, hooks = {}) {
    this.config = { ...TRAINER_DEFAULTS, ...config };
    this.hooks = hooks;
    this.rng = parallelRng(this.config.seed ?? 1);
    this.workers = [];
    this.pending = new Map();
    this.nextId = 1;
    this.workerUrl = null;
    this.failure = null;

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

    this.running = false;
    this.paused = false;
    this.stopped = false;
    this.startedAt = 0;
    this.history = [];
    this.bestNet = null;
    this.best = null;
    this.gamesDone = 0;
    this.gamesTotal = 0;
    this.samplesSoFar = 0;
    this.currentGeneration = 0;
  }

  pause() { if (this.running) this.paused = true; }
  resume() { this.paused = false; }
  stop() { this.stopped = true; this.paused = false; }

  async waitIfPaused() {
    while (this.paused && !this.stopped) await parallelSleep(120);
  }

  fail(err) {
    this.failure = err;
    for (const pending of this.pending.values()) pending.reject(err);
    this.pending.clear();
  }

  onMessage(_worker, msg) {
    if (msg.type === "gameDone") {
      this.gamesDone++;
      this.hooks.onProgress?.({
        phase: "self-play",
        generation: this.currentGeneration,
        games: this.gamesTotal,
        game: this.gamesDone,
        samples: this.samplesSoFar,
        elapsed: Date.now() - this.startedAt,
      });
      return;
    }
    const pending = this.pending.get(msg.id);
    if (!pending) return;
    this.pending.delete(msg.id);
    if (msg.type === "error") pending.reject(new Error(msg.message));
    else pending.resolve(msg);
  }

  call(worker, message, transfer = []) {
    const id = this.nextId++;
    message.id = id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        worker.postMessage(message, transfer);
      } catch (err) {
        this.pending.delete(id);
        reject(err);
      }
    });
  }

  async initPool() {
    if (this.workers.length) return;
    const b64 = globalThis.TTR_WORKER_SOURCE_B64;
    if (!b64) throw new Error("worker bundle is missing; run npm run build");

    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    this.workerUrl = URL.createObjectURL(new Blob([bytes], { type: "text/javascript" }));

    const count = Math.max(1, Math.min(32, Math.floor(this.config.workers) || 1));
    for (let i = 0; i < count; i++) {
      const worker = new Worker(this.workerUrl);
      worker.onmessage = (event) => this.onMessage(worker, event.data);
      worker.onerror = (event) => this.fail(new Error(event.message || "worker crashed"));
      this.workers.push(worker);
    }

    await Promise.all(this.workers.map((worker, i) => this.call(worker, {
      type: "init",
      obsSize: OBS_SIZE,
      actionCount: ACTION_COUNT,
      hidden: this.net.hidden,
      seed: ((this.config.seed ?? 1) + i * 97) >>> 0,
    })));
  }

  stopWorkers() {
    for (const worker of this.workers) worker.terminate();
    this.workers = [];
    this.pending.clear();
    if (this.workerUrl) {
      URL.revokeObjectURL(this.workerUrl);
      this.workerUrl = null;
    }
  }

  async run() {
    if (this.running) return;
    this.running = true;
    this.paused = false;
    this.stopped = false;
    this.failure = null;
    this.history = [];
    this.bestNet = null;
    this.best = null;
    this.selfPlay = emptySelfPlayStats(ROUTES.length);
    const baseGeneration = Math.max(0, Math.floor(this.config.startGeneration ?? 0));
    this.generationsTrained = baseGeneration;
    this.startedAt = Date.now();

    const cfg = this.config;
    const H = this.hooks;
    let wasStopped = false;

    try {
      H.onStatus?.(`Starting ${cfg.workers} CPU workers…`);
      await this.initPool();
      H.onLog?.(`Using ${this.workers.length} CPU worker threads.`);

      // Effective batch is batch × workers; scale the learning rate modestly
      // with the worker count (capped to avoid destabilising short runs).
      const lrScale = Math.min(2, Math.sqrt(this.workers.length));
      this.effectiveLr = cfg.lr * lrScale;
      H.onLog?.(`Learning rate: ${cfg.lr} × ${lrScale.toFixed(2)} = ${this.effectiveLr.toFixed(5)}`);

      for (let runGeneration = 1; runGeneration <= cfg.generations; runGeneration++) {
        const gen = baseGeneration + runGeneration;
        if (this.stopped) { wasStopped = true; break; }
        await this.waitIfPaused();
        this.currentGeneration = gen;

        const behavior = cfg.behavior === "auto"
          ? (runGeneration === 1 ? "heuristic" : "mixed")
          : cfg.behavior;
        H.onStatus?.(`Generation ${gen} · self-play on ${this.workers.length} workers`);
        H.onLog?.(`Generation ${gen} — ${cfg.gamesPerGen} self-play games · behavior ${behavior}`);

        this.gamesDone = 0;
        this.gamesTotal = cfg.gamesPerGen;
        this.samplesSoFar = 0;

        const gameCounts = splitCounts(cfg.gamesPerGen, this.workers.length);
        const collectTasks = this.workers.map((worker, i) => {
          if (!gameCounts[i]) return null;
          return this.call(worker, {
            type: "collect",
            games: gameCounts[i],
            startSeed: (cfg.seed + gen * 100003 + i * 10007) >>> 0,
            seed: (cfg.seed + gen * 17 + i * 31) >>> 0,
            config: {
              variant: cfg.variant,
              players: cfg.players,
              behavior,
              epsilon: cfg.epsilon,
            },
            weights: this.net.getWeights(),
          });
        });

        const payloads = await Promise.all(collectTasks);
        if (this.stopped) { wasStopped = true; break; }

        let genScoreSum = 0;
        let genPlayers = 0;
        for (const payload of payloads) {
          if (!payload?.stats) continue;
          mergeSelfPlayStats(this.selfPlay, payload.stats);
          genScoreSum += payload.stats.scoreSum;
          genPlayers += payload.stats.players;
        }
        const packed = concatPacked(payloads.filter(Boolean).map((p) => p.packed));
        if (packed.n === 0) throw new Error("self-play produced no decisions");
        this.samplesSoFar = packed.n;
        H.onProgress?.({
          phase: "self-play",
          generation: gen,
          games: cfg.gamesPerGen,
          game: cfg.gamesPerGen,
          samples: packed.n,
          elapsed: Date.now() - this.startedAt,
        });
        H.onLog?.(`Generation ${gen} — collected ${packed.n.toLocaleString()} decisions`);

        let lastStats = { lossP: 0, lossV: 0, accuracy: 0 };
        const perWorkerBatch = Math.max(1, cfg.batch);
        const effectiveBatch = perWorkerBatch * this.workers.length;
        H.onLog?.(`Training: ${this.workers.length} workers × ${perWorkerBatch} = ${effectiveBatch} samples per step`);

        for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
          await this.waitIfPaused();
          if (this.stopped) { wasStopped = true; break; }

          const shuffled = shufflePacked(packed, this.rng);
          const steps = Math.ceil(shuffled.n / effectiveBatch);

          for (let step = 0; step < steps; step++) {
            await this.waitIfPaused();
            if (this.stopped) { wasStopped = true; break; }

            const batchStart = step * effectiveBatch;
            const batchEnd = Math.min(batchStart + effectiveBatch, shuffled.n);
            const counts = splitCounts(batchEnd - batchStart, this.workers.length);
            const weights = this.net.getWeights();
            let offset = batchStart;
            const tasks = this.workers.map((worker, i) => {
              const n = counts[i];
              if (!n) return null;
              const shard = takePacked(shuffled, offset, n);
              offset += n;
              return this.call(worker, {
                type: "grad",
                weights,
                packed: packedPayload(shard),
              }, shard.transfer);
            });

            const results = (await Promise.all(tasks)).filter(Boolean);
            if (this.stopped) { wasStopped = true; break; }

            const size = this.net.weightSize;
            const blended = new Float32Array(size);
            let total = 0;
            let stepLossP = 0;
            let stepLossV = 0;
            let stepAcc = 0;
            for (const result of results) {
              const n = Math.max(1, result.samples);
              total += n;
              const g = result.gradients;
              for (let k = 0; k < size; k++) blended[k] += g[k] * n;
              stepLossP += result.lossP * n;
              stepLossV += result.lossV * n;
              stepAcc += result.accuracy * n;
            }
            if (total > 0) {
              for (let k = 0; k < size; k++) blended[k] /= total;
              this.net.setGradients(blended);
              this.net.step(this.effectiveLr, 1);
            }

            H.onProgress?.({
              phase: "train",
              generation: gen,
              epoch,
              epochs: cfg.epochs,
              batch: step + 1,
              batches: steps,
              lossP: stepLossP / Math.max(1, total),
              lossV: stepLossV / Math.max(1, total),
              accuracy: stepAcc / Math.max(1, total),
              elapsed: Date.now() - this.startedAt,
            });
          }
          if (wasStopped) break;

          // Honest post-epoch metric for the updated global model.
          lastStats = validationStats(this.net, packed);
          H.onProgress?.({
            phase: "train",
            generation: gen,
            epoch,
            epochs: cfg.epochs,
            batch: steps,
            batches: steps,
            lossP: lastStats.lossP,
            lossV: lastStats.lossV,
            accuracy: lastStats.accuracy,
            elapsed: Date.now() - this.startedAt,
          });
        }
        if (wasStopped) break;

        H.onStatus?.(`Generation ${gen} · evaluating vs heuristic on ${this.workers.length} workers`);
        const evalCounts = splitCounts(cfg.evalGames, this.workers.length);
        const evalWeights = this.net.getWeights();
        let evalBase = 0;
        const evalTasks = this.workers.map((worker, i) => {
          const n = evalCounts[i];
          const startIndex = evalBase;
          evalBase += n;
          if (!n) return null;
          return this.call(worker, {
            type: "evaluate",
            weights: evalWeights,
            games: n,
            startIndex,
            seed: (cfg.seed + 9001 + i * 101) >>> 0,
            seedBase: (cfg.seed + 5000) >>> 0,
            config: {
              variant: cfg.variant,
              numPlayers: cfg.players,
              opponentEpsilon: cfg.evalEpsilon ?? 0.1,
            },
          });
        });
        const evalResults = (await Promise.all(evalTasks)).filter(Boolean);
        let wins = 0;
        let evalGames = 0;
        let evalScore = 0;
        for (const r of evalResults) {
          wins += r.wins;
          evalGames += r.games;
          evalScore += r.score;
        }
        const evalResult = {
          winRate: evalGames ? wins / evalGames : 0,
          avgScore: evalGames ? evalScore / evalGames : 0,
          games: evalGames,
        };

        const summary = {
          generation: gen,
          runGeneration,
          behavior,
          samples: packed.n,
          lossP: lastStats.lossP,
          lossV: lastStats.lossV,
          accuracy: lastStats.accuracy,
          winRate: evalResult.winRate,
          avgScore: evalResult.avgScore,
          evalGames: evalResult.games,
          elapsed: Date.now() - this.startedAt,
          workers: this.workers.length,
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
          `Generation ${gen} — policy ${lastStats.lossP.toFixed(3)} · value ${lastStats.lossV.toFixed(3)}`
          + ` · acc ${(lastStats.accuracy * 100).toFixed(0)}% · vs heuristic ${(evalResult.winRate * 100).toFixed(0)}%`
          + ` · ${this.workers.length} workers`,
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
      this.stopWorkers();
      const decorate = (net) => {
        const m = net.toJSON();
        m.variant = cfg.variant;
        m.players = cfg.players;
        m.workers = this.workers.length;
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
        elapsed: Date.now() - this.startedAt,
        generationsTrained: this.generationsTrained,
      });
    }
  }
}
