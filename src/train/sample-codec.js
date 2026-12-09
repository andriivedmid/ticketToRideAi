// Compact, transferable sample buffers used between the trainer and workers.
//
// Each decision is: observation (Float32Array × OBS_SIZE), action mask
// (Uint8Array × ACTION_COUNT), one behaviour action, one expert target and a
// final reward. Packing them into a handful of large typed arrays keeps the
// postMessage cost low compared with sending thousands of small objects.

import { OBS_SIZE } from "../engine/encode.js";
import { ACTION_COUNT } from "../engine/game.js";

export const SAMPLE_OBS = OBS_SIZE;
export const SAMPLE_ACTIONS = ACTION_COUNT;

export function packSamples(samples) {
  const n = samples.length;
  const obs = new Float32Array(n * OBS_SIZE);
  const masks = new Uint8Array(n * ACTION_COUNT);
  const actions = new Int16Array(n);
  const targets = new Int16Array(n);
  const zs = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const s = samples[i];
    obs.set(s.obs, i * OBS_SIZE);
    masks.set(s.mask, i * ACTION_COUNT);
    actions[i] = s.action;
    targets[i] = s.target ?? s.action;
    zs[i] = s.z;
  }

  return {
    n,
    obs,
    masks,
    actions,
    targets,
    zs,
    transfer: [obs.buffer, masks.buffer, actions.buffer, targets.buffer, zs.buffer],
  };
}

export function unpackSamples(packed) {
  const out = new Array(packed.n);
  for (let i = 0; i < packed.n; i++) {
    out[i] = {
      obs: packed.obs.subarray(i * OBS_SIZE, (i + 1) * OBS_SIZE),
      mask: packed.masks.subarray(i * ACTION_COUNT, (i + 1) * ACTION_COUNT),
      action: packed.actions[i],
      target: packed.targets[i],
      z: packed.zs[i],
    };
  }
  return out;
}

export function concatPacked(list) {
  const items = (list ?? []).filter((p) => p && p.n > 0);
  const n = items.reduce((a, p) => a + p.n, 0);
  const obs = new Float32Array(n * OBS_SIZE);
  const masks = new Uint8Array(n * ACTION_COUNT);
  const actions = new Int16Array(n);
  const targets = new Int16Array(n);
  const zs = new Float32Array(n);

  let at = 0;
  for (const p of items) {
    obs.set(p.obs, at * OBS_SIZE);
    masks.set(p.masks, at * ACTION_COUNT);
    actions.set(p.actions, at);
    targets.set(p.targets, at);
    zs.set(p.zs, at);
    at += p.n;
  }

  return {
    n,
    obs,
    masks,
    actions,
    targets,
    zs,
    transfer: [obs.buffer, masks.buffer, actions.buffer, targets.buffer, zs.buffer],
  };
}

export function takePacked(packed, start, count) {
  const n = Math.max(0, Math.min(count, packed.n - start));
  const obs = packed.obs.slice(start * OBS_SIZE, (start + n) * OBS_SIZE);
  const masks = packed.masks.slice(start * ACTION_COUNT, (start + n) * ACTION_COUNT);
  const actions = packed.actions.slice(start, start + n);
  const targets = packed.targets.slice(start, start + n);
  const zs = packed.zs.slice(start, start + n);
  return {
    n,
    obs,
    masks,
    actions,
    targets,
    zs,
    transfer: [obs.buffer, masks.buffer, actions.buffer, targets.buffer, zs.buffer],
  };
}

export function shufflePacked(packed, rng) {
  const order = new Uint32Array(packed.n);
  for (let i = 0; i < order.length; i++) order[i] = i;
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = order[i];
    order[i] = order[j];
    order[j] = tmp;
  }

  const n = packed.n;
  const obs = new Float32Array(n * OBS_SIZE);
  const masks = new Uint8Array(n * ACTION_COUNT);
  const actions = new Int16Array(n);
  const targets = new Int16Array(n);
  const zs = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const src = order[i];
    obs.set(packed.obs.subarray(src * OBS_SIZE, (src + 1) * OBS_SIZE), i * OBS_SIZE);
    masks.set(packed.masks.subarray(src * ACTION_COUNT, (src + 1) * ACTION_COUNT), i * ACTION_COUNT);
    actions[i] = packed.actions[src];
    targets[i] = packed.targets[src];
    zs[i] = packed.zs[src];
  }

  return {
    n,
    obs,
    masks,
    actions,
    targets,
    zs,
    transfer: [obs.buffer, masks.buffer, actions.buffer, targets.buffer, zs.buffer],
  };
}

export function packedPayload(packed) {
  return {
    n: packed.n,
    obs: packed.obs,
    masks: packed.masks,
    actions: packed.actions,
    targets: packed.targets,
    zs: packed.zs,
  };
}
