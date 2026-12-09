// A compact PUCT-style MCTS used as the "Hard" opponent and as the template
// for plugging in a trained policy/value network. See README > Training an AI.

import { actionToIndex, applyAction, indexToAction, legalActions, rewardFor } from "../engine/game.js";
import { evaluateState, rolloutAction } from "./heuristic.js";

function makeNode(state, parent, action) {
  return {
    state,
    parent,
    action,
    children: null,
    untried: null,
    prior: null,
    n: 0,
    w: 0,
  };
}

function valueOf(state, rootPlayer, evaluator) {
  if (state.phase === "gameover") return rewardFor(state, rootPlayer);
  if (evaluator) return Math.max(-1, Math.min(1, evaluator(state, rootPlayer)));
  return Math.tanh(evaluateState(state, rootPlayer) / 60);
}

function rollout(state, rootPlayer, rng, maxDepth, evaluator) {
  let s = state;
  let depth = 0;
  while (s.phase !== "gameover" && depth < maxDepth) {
    const a = rolloutAction(s, rng);
    if (a === null) break;
    s = applyAction(s, indexToAction(a));
    depth++;
  }
  return valueOf(s, rootPlayer, evaluator);
}

function pickUntried(node, rng) {
  if (!node.prior) return node.untried.splice(Math.floor(rng() * node.untried.length), 1)[0];
  const weights = node.untried.map((a) => Math.max(node.prior[actionToIndex(a)] ?? 0, 1e-4));
  const total = weights.reduce((a, b) => a + b, 0);
  let r = rng() * total;
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r <= 0) return node.untried.splice(i, 1)[0];
  }
  return node.untried.pop();
}

function selectChild(node, c, rootPlayer) {
  const logN = Math.log(node.n + 1);
  let best = node.children[0];
  let bestScore = -Infinity;
  const maximize = node.state.current === rootPlayer;
  for (const child of node.children) {
    const mean = child.w / (child.n + 1);
    const explore = c * (child.prior ?? 1) * Math.sqrt(logN / (child.n + 1));
    const score = (maximize ? mean : -mean) + explore;
    if (score > bestScore) { bestScore = score; best = child; }
  }
  return best;
}

/**
 * @param {object} state
 * @param {object} [opts]
 * @param {number} [opts.iterations=100]
 * @param {number} [opts.c=1.35]
 * @param {number} [opts.maxRollout=40]
 * @param {() => number} [opts.rng]
 * @param {(state: object, player: number) => number} [opts.evaluator] leaf value in [-1,1]
 * @param {(state: object, player: number) => Float32Array} [opts.priors] masked policy over ACTION_COUNT
 * @returns {number} action index
 */
export function mctsAction(state, opts = {}) {
  const rootPlayer = state.current;
  const iterations = opts.iterations ?? 100;
  const c = opts.c ?? 1.35;
  const maxRollout = opts.maxRollout ?? 40;
  const rng = opts.rng ?? Math.random;
  const evaluator = opts.evaluator;
  const priors = opts.priors;

  // Search states do not need the UI log; stripping it keeps cloning cheap.
  const rootState = state.log && state.log.length ? { ...state, log: [] } : state;
  const root = makeNode(rootState, null, null);
  root.untried = legalActions(state);
  root.children = [];
  root.prior = priors ? priors(rootState, rootPlayer) : null;

  for (let it = 0; it < iterations; it++) {
    let node = root;

    while (true) {
      if (node.untried === null) {
        node.untried = legalActions(node.state);
        node.prior = priors ? priors(node.state, node.state.current) : null;
      }
      if (node.children === null) node.children = [];
      if (node.state.phase === "gameover") break;
      if (node.untried.length > 0) break;
      if (node.children.length === 0) break;
      node = selectChild(node, c, rootPlayer);
    }

    if (node.state.phase !== "gameover" && node.untried && node.untried.length > 0) {
      const action = pickUntried(node, rng);
      const child = makeNode(applyAction(node.state, action), node, action);
      child.prior = node.prior ? (node.prior[actionToIndex(action)] ?? 1e-4) : 1;
      node.children.push(child);
      node = child;
    }

    const reward = rollout(node.state, rootPlayer, rng, maxRollout, evaluator);
    for (let n = node; n; n = n.parent) {
      n.n++;
      n.w += reward;
    }
  }

  let best = root.children[0];
  for (const child of root.children) {
    if (child.n > best.n || (child.n === best.n && child.w > best.w)) best = child;
  }
  return best ? actionToIndex(best.action) : null;
}
