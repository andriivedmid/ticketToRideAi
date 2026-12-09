// Adapter that turns a trained policy/value model into a Hard-mode opponent.
// The model supplies priors and leaf values; MCTS does the search.

import { ACTION_COUNT } from "../engine/game.js";
import { OBS_SIZE } from "../engine/encode.js";
import { mctsAction } from "./mcts.js";
import { nnEvaluator } from "./nn.js";

/**
 * @param {object} model JSON exported by train.html / train_nn.py
 * @param {{iterations?: number, maxRollout?: number}} [options]
 * @returns {(state: object, rng?: () => number) => number}
 */
export function createNeuralMcts(model, options = {}) {
  if (!model || model.obsSize !== OBS_SIZE || model.actionCount !== ACTION_COUNT) {
    throw new Error(
      `model expects ${model?.obsSize ?? "?"} observations / ${model?.actionCount ?? "?"} actions; `
      + `this build uses ${OBS_SIZE} / ${ACTION_COUNT}`,
    );
  }
  const brain = nnEvaluator(model);
  const iterations = options.iterations ?? 48;
  const maxRollout = options.maxRollout ?? 24;

  return (state, rng = Math.random) => mctsAction(state, {
    iterations,
    maxRollout,
    rng,
    priors: brain.priors,
    evaluator: brain.value,
  });
}
