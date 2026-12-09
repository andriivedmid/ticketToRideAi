// Self-play collection and evaluation helpers shared by the browser trainer,
// the CLI self-play generator and tests.

import {
  actionMask, applyAction, createGame, indexToAction, rewardFor,
} from "../engine/game.js";
import { encodeObservation } from "../engine/encode.js";
import { heuristicAction } from "../ai/heuristic.js";

export function emptySelfPlayStats(routeCount) {
  return {
    games: 0,
    players: 0,
    scoreSum: 0,
    draws: 0,
    routeCounts: new Array(routeCount).fill(0),
  };
}

export function mergeSelfPlayStats(target, stats) {
  if (!stats) return target;
  target.games += stats.games ?? 0;
  target.players += stats.players ?? 0;
  target.scoreSum += stats.scoreSum ?? 0;
  target.draws += stats.draws ?? 0;
  for (const id of stats.claims ?? []) {
    target.routeCounts[id] = (target.routeCounts[id] ?? 0) + 1;
  }
  return target;
}

export function randomLegalIndex(mask, rng) {
  let count = 0;
  let pick = -1;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    count++;
    if (rng() < 1 / count) pick = i;
  }
  return pick;
}

export function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/**
 * Play one game and return every decision with its final reward.
 * behavior: "heuristic" | "mixed" | "network".
 */
export function collectGameSamples(state, opts = {}) {
  const {
    net = null,
    behavior = "heuristic",
    epsilon = 0.1,
    rng = Math.random,
    maxMoves = 5000,
  } = opts;

  let s = state;
  const trajectory = [];
  let guard = 0;

  while (s.phase !== "gameover" && guard++ < maxMoves) {
    const actor = s.phase === "draft" ? s.draftIdx : s.current;
    const obs = encodeObservation(s, actor);
    const mask = actionMask(s);

    // The expert label is what DAgger imitates: even when the net chooses the
    // move that is actually played, we train the policy on the heuristic's
    // preferred move at this visited state.
    const expert = heuristicAction(s, rng, { epsilon: 0, noise: 0 });
    if (expert == null || expert < 0) break;

    let idx = null;
    const useNet = net && (
      behavior === "network" || (behavior === "mixed" && rng() < 0.5)
    );
    if (useNet) {
      if (rng() < epsilon) idx = randomLegalIndex(mask, rng);
      else idx = net.predict(obs, mask).action;
    }
    if (idx == null || !mask[idx] || idx < 0) {
      idx = rng() < epsilon ? randomLegalIndex(mask, rng) : expert;
    }
    if (idx == null || idx < 0 || !mask[idx]) break;

    trajectory.push({ obs, mask, action: idx, target: expert, player: actor });
    s = applyAction(s, indexToAction(idx));
  }

  const results = s.results ?? [];
  const scores = results.map((r) => r.total);
  const mean = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : 0;
  const draws = trajectory.reduce((n, d) => n + (d.action < 6 ? 1 : 0), 0);
  const claims = [];
  s.claimed.forEach((owner, i) => { if (owner >= 0) claims.push(i); });
  const stats = {
    games: 1,
    players: results.length,
    scoreSum: scores.reduce((a, b) => a + b, 0),
    draws,
    claims,
  };

  const samples = trajectory.map((d) => ({
    obs: d.obs,
    mask: d.mask,
    action: d.action,
    target: d.target ?? d.action,
    player: d.player,
    z: rewardFor(s, d.player),
    margin: scores.length
      ? Math.max(-1, Math.min(1, (scores[d.player] - mean) / 40))
      : 0,
  }));

  return { samples, state: s, decisions: trajectory.length, stats };
}

/** One evaluation game: the net takes `netSeat`, the heuristic takes the rest. */
export function evaluationGame({ variant, numPlayers, net, netSeat = 0, opponentEpsilon = 0, rng = Math.random, seed = 1 }) {
  let s = createGame({ numPlayers, seed, variant });
  let guard = 0;

  while (s.phase !== "gameover" && guard++ < 5000) {
    const actor = s.phase === "draft" ? s.draftIdx : s.current;
    let idx = null;
    if (actor === netSeat) {
      const obs = encodeObservation(s, actor);
      const mask = actionMask(s);
      idx = net.predict(obs, mask).action;
      if (idx < 0 || !mask[idx]) idx = randomLegalIndex(mask, rng);
    } else {
      idx = heuristicAction(s, rng, { epsilon: opponentEpsilon, noise: 0.35 });
    }
    if (idx == null || idx < 0) break;
    s = applyAction(s, indexToAction(idx));
  }

  const result = s.results?.[netSeat];
  return {
    won: s.winner ? s.winner.includes(netSeat) : false,
    total: result?.total ?? 0,
    tickets: result ? `${result.completedCount}/${result.ticketsTotal}` : "0/0",
    turns: s.turn,
  };
}

/** Play the net against the heuristic, rotating seats to avoid seat bias. */
export function evaluateNet(net, {
  variant = "usa", numPlayers = 2, games = 12, opponentEpsilon = 0, rng = Math.random,
} = {}) {
  let wins = 0;
  let score = 0;
  let played = 0;
  for (let i = 0; i < games; i++) {
    const netSeat = i % numPlayers;
    const r = evaluationGame({
      variant, numPlayers, net, netSeat, opponentEpsilon, rng,
      seed: (0x51ed + i * 7919) >>> 0,
    });
    if (r.won) wins++;
    score += r.total;
    played++;
  }
  return {
    winRate: played ? wins / played : 0,
    avgScore: played ? score / played : 0,
    games: played,
  };
}
