// Heuristic opponent + fast rollout policy.
//
// Not a neural net: this is the baseline the UI plays against and the policy
// used to bootstrap self-play data before a network is trained.

import { CITIES, ROUTES } from "../engine/map.js";
import { COLORS, COLOR_INDEX, GRAY, LOCO, ROUTE_POINTS } from "../engine/constants.js";
import {
  actionToIndex, canClaim, isConnected, legalActions, paymentFor, playerAdjacency,
} from "../engine/game.js";

/* ------------------------------------------------------------------ */
/* Static graph analysis                                               */
/* ------------------------------------------------------------------ */

const PATH_CACHE = new Map();

const GRAPH = Array.from({ length: CITIES.length }, () => []);
ROUTES.forEach((r, i) => {
  GRAPH[r.a].push([r.b, r.len]);
  GRAPH[r.b].push([r.a, r.len]);
});

/** Dijkstra with several zero-cost sources (a player's connected component). */
function multiSource(sources) {
  const dist = new Array(CITIES.length).fill(Infinity);
  const done = new Uint8Array(CITIES.length);
  for (const s of sources) dist[s] = 0;
  for (let iter = 0; iter < CITIES.length; iter++) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < CITIES.length; i++) {
      if (!done[i] && dist[i] < best) { best = dist[i]; u = i; }
    }
    if (u === -1) break;
    done[u] = 1;
    for (const [v, len] of GRAPH[u]) {
      const nd = dist[u] + len;
      if (nd < dist[v]) dist[v] = nd;
    }
  }
  return dist;
}

/** Cheapest route set (by train cars) between two cities. */
export function shortestPath(a, b) {
  if (a === b) return { len: 0, routes: new Set() };
  const key = a < b ? `${a}-${b}` : `${b}-${a}`;
  const hit = PATH_CACHE.get(key);
  if (hit) return hit;

  const dist = new Array(CITIES.length).fill(Infinity);
  const prev = new Array(CITIES.length).fill(null); // {city, route}
  dist[a] = 0;
  const done = new Uint8Array(CITIES.length);
  for (let iter = 0; iter < CITIES.length; iter++) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < CITIES.length; i++) {
      if (!done[i] && dist[i] < best) { best = dist[i]; u = i; }
    }
    if (u === -1) break;
    done[u] = 1;
    for (let r = 0; r < ROUTES.length; r++) {
      const rr = ROUTES[r];
      let v = -1;
      if (rr.a === u) v = rr.b;
      else if (rr.b === u) v = rr.a;
      if (v === -1) continue;
      const nd = dist[u] + rr.len;
      if (nd < dist[v]) { dist[v] = nd; prev[v] = { city: u, route: r }; }
    }
  }

  const routes = new Set();
  let cur = b;
  while (cur !== a && prev[cur]) { routes.add(prev[cur].route); cur = prev[cur].city; }
  const result = { len: dist[b], routes };
  PATH_CACHE.set(key, result);
  return result;
}

function components(s, playerIdx) {
  const parent = Array.from({ length: CITIES.length }, (_, i) => i);
  const find = (x) => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  const union = (a, b) => { const ra = find(a), rb = find(b); if (ra !== rb) parent[ra] = rb; };
  const adj = playerAdjacency(s, playerIdx);
  for (let c = 0; c < CITIES.length; c++) for (const n of adj[c]) union(c, n);
  return { find };
}

function analyze(s, playerIdx) {
  const { find } = components(s, playerIdx);
  const p = s.players[playerIdx];
  const complete = [];
  const open = [];
  for (const t of p.tickets) {
    (find(t.a) === find(t.b) ? complete : open).push(t);
  }
  // Colour demand implied by the cheapest path for every open ticket, plus the
  // "frontier": unclaimed routes that lie on a cheapest way to join the two
  // components that currently hold the ticket's endpoints.
  const need = new Array(COLORS.length).fill(0);
  const ticketPaths = [];
  for (const t of open) {
    const path = shortestPath(t.a, t.b);
    for (const r of path.routes) {
      const route = ROUTES[r];
      const w = route.len / Math.max(1, path.routes.size);
      if (route.color === GRAY) {
        for (let c = 0; c < COLORS.length; c++) need[c] += w / COLORS.length;
      } else {
        need[COLOR_INDEX[route.color]] += w;
      }
    }

    const ca = find(t.a);
    const cb = find(t.b);
    const sourcesA = [];
    const sourcesB = [];
    for (let c = 0; c < CITIES.length; c++) {
      if (find(c) === ca) sourcesA.push(c);
      if (find(c) === cb) sourcesB.push(c);
    }
    const dA = multiSource(sourcesA);
    const dB = multiSource(sourcesB);
    // Only routes that touch one of our two components can extend the line.
    const usable = (rr) => dA[rr.a] === 0 || dA[rr.b] === 0 || dB[rr.a] === 0 || dB[rr.b] === 0;
    let best = Infinity;
    for (let r = 0; r < ROUTES.length; r++) {
      if (s.claimed[r] !== -1) continue;
      const rr = ROUTES[r];
      if (!usable(rr)) continue;
      const cand = Math.min(dA[rr.a] + rr.len + dB[rr.b], dA[rr.b] + rr.len + dB[rr.a]);
      if (cand < best) best = cand;
    }
    const frontier = new Set();
    if (best < Infinity) {
      for (let r = 0; r < ROUTES.length; r++) {
        if (s.claimed[r] !== -1) continue;
        const rr = ROUTES[r];
        if (!usable(rr)) continue;
        const cand = Math.min(dA[rr.a] + rr.len + dB[rr.b], dA[rr.b] + rr.len + dB[rr.a]);
        if (cand <= best + 1e-6) frontier.add(r);
      }
    }
    ticketPaths.push({ ticket: t, ...path, frontier, cost: best });
  }
  // Finish one ticket at a time: the closest ticket pulls hardest.
  ticketPaths.sort((a, b) => a.cost - b.cost);
  ticketPaths.forEach((tp, idx) => {
    tp.rankFactor = idx === 0 ? 1 : idx === 1 ? 0.55 : 0.3;
  });
  const maxNeed = Math.max(1, ...need);
  for (let c = 0; c < need.length; c++) need[c] /= maxNeed;
  return { find, complete, open, ticketPaths, need, p };
}

/* ------------------------------------------------------------------ */
/* Scoring individual actions                                          */
/* ------------------------------------------------------------------ */

function scoreClaim(s, playerIdx, routeIdx, a) {
  const route = ROUTES[routeIdx];
  const pay = paymentFor(s, playerIdx, routeIdx);
  if (!pay) return -Infinity;

  // Claiming off-plan routes is mostly a late-game / spare-card luxury.
  let v = a.ticketPaths.length === 0
    ? 6 + ROUTE_POINTS[route.len] * 0.5 + route.len * 0.2
    : 0.2 + route.len * 0.1;
  v -= pay.locos * 1.15; // locomotives are scarce wilds

  const ca = a.find(route.a);
  const cb = a.find(route.b);

  for (const { ticket, routes, frontier, cost, rankFactor } of a.ticketPaths) {
    if (frontier && frontier.has(routeIdx)) {
      // Prefer finishing the cheapest ticket first: near-complete tickets get
      // the strongest pull, distant ones stay on the radar.
      const focus = Math.max(0.8, Math.min(2.5, 16 / Math.max(5, cost)));
      v += (12 + ticket.points * 1.2) * focus * (rankFactor ?? 1);
    } else if (routes.has(routeIdx)) {
      v += 1.6 + ticket.points * 0.10;
    }
    if (ca !== cb && !isConnected(s, playerIdx, ticket.a, ticket.b)) {
      const fa = a.find(ticket.a);
      const fb = a.find(ticket.b);
      const bridged = (fa === ca && fb === cb) || (fa === cb && fb === ca);
      if (bridged) v += 20 + ticket.points * 2;
    }
  }

  // Slight preference for extending our own network over isolated segments.
  const adj = playerAdjacency(s, playerIdx);
  if (adj[route.a].length || adj[route.b].length) v += 0.9;
  return v;
}

function scoreDraw(s, playerIdx, card, a) {
  const p = s.players[playerIdx];
  const total = p.hand.reduce((x, y) => x + y, 0);
  if (card === LOCO) return 4.2;
  const base = 1.6 + 3.4 * a.need[card];
  const scarcity = p.hand[card] >= 6 ? -0.6 : 0;
  const handPressure = total < 5 ? 0.8 : 0;
  return base + scarcity + handPressure;
}

function scoreTickets(s, playerIdx, a) {
  const p = s.players[playerIdx];
  const openCount = a.open.length;
  if (s.ticketDeck.length === 0) return -Infinity;
  const trains = p.trains;
  if (trains < 6) return -1;
  if (openCount === 0) return 14;
  if (s.turn < 10) return 3.2;
  if (openCount <= 1 && s.turn < 30) return 4.5;
  if (openCount >= 4) return -3;
  return 0.4;
}

/* ------------------------------------------------------------------ */
/* Destination-ticket draft                                            */
/* ------------------------------------------------------------------ */

function scoreTicketForKeep(s, playerIdx, t, idx) {
  const p = s.players[playerIdx];
  const adj = playerAdjacency(s, playerIdx);
  if (isConnected(s, playerIdx, t.a, t.b, adj)) return 100 + t.points;
  const path = shortestPath(t.a, t.b);
  const cost = path.len;
  // Only keep a ticket we can plausibly finish with the trains we have left.
  const slack = p.trains - cost;
  if (slack < 2) return -20 + t.points * 0.2;
  return t.points + slack * 0.15;
}

function bitCount(n) {
  let c = 0;
  while (n) { c += n & 1; n >>= 1; }
  return c;
}

// Choose the best subset of the revealed tickets. Enumerating at most 2^5
// subsets lets the same code serve 3-ticket draws, Big Cities (4) and Mega (5).
function chooseTicketMask(s, playerIdx, rng) {
  const pending = s.pendingTickets ?? [];
  const min = s.phase === "draft" ? s.rules.keepMin : s.rules.keepDrawMin;
  const adj = playerAdjacency(s, playerIdx);
  const infos = pending.map((t, i) => {
    const path = shortestPath(t.a, t.b);
    return {
      i, t, path,
      cost: path.len,
      done: isConnected(s, playerIdx, t.a, t.b, adj),
    };
  });

  let bestMask = 0;
  let bestScore = -Infinity;
  for (let mask = 1; mask < (1 << infos.length); mask++) {
    if (bitCount(mask) < min) continue;
    const chosen = infos.filter((x) => mask & (1 << x.i));
    const routeCounts = new Map();
    let score = 0;
    for (const c of chosen) {
      score += c.done ? c.t.points + 5 : c.t.points;
      for (const r of c.path.routes) routeCounts.set(r, (routeCounts.get(r) ?? 0) + 1);
    }
    // Shared track is cheap track: reward overlapping ticket corridors.
    let unionCost = 0;
    let sharedCars = 0;
    for (const [r, count] of routeCounts) {
      unionCost += ROUTES[r].len;
      if (count > 1) sharedCars += ROUTES[r].len * (count - 1);
    }
    score += sharedCars * 1.15;

    if (s.phase === "draft") {
      score -= Math.max(0, unionCost - 36) * 2.2;
      score += (chosen.length - min) * 0.4;
    } else {
      const trains = s.players[playerIdx].trains;
      score -= unionCost * 0.18;
      for (const c of chosen) {
        if (!c.done) score -= Math.max(0, c.cost - trains) * 4;
      }
    }

    if (score > bestScore) { bestScore = score; bestMask = mask; }
  }
  return bestMask || ((1 << Math.min(min, infos.length)) - 1);
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

export function heuristicAction(state, rng = Math.random, opts = {}) {
  const s = state;
  if (s.phase === "draft" || s.phase === "tickets") {
    return actionToIndex({ type: "keep", mask: chooseTicketMask(s, s.phase === "draft" ? s.draftIdx : s.current, rng) });
  }
  const actions = legalActions(s);
  if (actions.length === 0) return null;

  if (rng() < (opts.epsilon ?? 0)) {
    return actionToIndex(actions[Math.floor(rng() * actions.length)]);
  }

  const playerIdx = s.current;
  const a = analyze(s, playerIdx);
  let best = actions[0];
  let bestScore = -Infinity;

  for (const action of actions) {
    let v;
    if (action.type === "route") v = scoreClaim(s, playerIdx, action.route, a);
    else if (action.type === "deck") v = 1.9 + 2.6 * (a.need.reduce((x, y) => x + y, 0) / COLORS.length);
    else if (action.type === "faceUp") v = scoreDraw(s, playerIdx, s.faceUp[action.slot], a);
    else if (action.type === "tickets") v = scoreTickets(s, playerIdx, a);
    else v = 0;

    // Small noise keeps games varied without making the bot erratic.
    v += (rng() - 0.5) * (opts.noise ?? 0.6);
    if (v > bestScore) { bestScore = v; best = action; }
  }
  return actionToIndex(best);
}

/** Cheap policy used inside MCTS rollouts. */
export function rolloutAction(s, rng) {
  if (s.phase === "draft" || s.phase === "tickets") {
    const pending = s.pendingTickets ?? [];
    if (s.phase === "draft") {
      // Keep the most valuable tickets required by the variant (2-3).
      const min = s.rules.keepMin;
      const order = pending.map((t, i) => [t.points, i]).sort((x, y) => y[0] - x[0]);
      let mask = 0;
      for (let k = 0; k < Math.min(min, order.length); k++) mask |= 1 << order[k][1];
      return actionToIndex({ type: "keep", mask });
    }
    return actionToIndex({ type: "keep", mask: 1 << Math.floor(rng() * Math.max(1, pending.length)) });
  }
  const actions = legalActions(s);
  if (actions.length === 0) return null;
  const claims = actions.filter((x) => x.type === "route");
  if (claims.length && rng() < 0.75) {
    // Prefer longer routes.
    claims.sort((x, y) => ROUTES[y.route].len - ROUTES[x.route].len);
    const pick = claims[Math.min(claims.length - 1, Math.floor(rng() * Math.min(3, claims.length)))];
    return actionToIndex(pick);
  }
  const draws = actions.filter((x) => x.type === "faceUp" || x.type === "deck");
  if (draws.length) {
    const faceLoco = draws.find((x) => x.type === "faceUp" && s.faceUp[x.slot] === LOCO);
    if (faceLoco && rng() < 0.8) return actionToIndex(faceLoco);
    return actionToIndex(draws[Math.floor(rng() * draws.length)]);
  }
  const tickets = actions.find((x) => x.type === "tickets");
  if (tickets) return actionToIndex(tickets);
  return actionToIndex(actions[Math.floor(rng() * actions.length)]);
}

/** Rough material evaluation, from `playerIdx`'s point of view. */
export function evaluateState(s, playerIdx) {
  if (s.results) {
    return s.results[playerIdx].total - Math.max(...s.results.map((r) => r.total));
  }
  const me = s.players[playerIdx];
  const adj = playerAdjacency(s, playerIdx);
  let ticketValue = 0;
  for (const t of me.tickets) ticketValue += isConnected(s, playerIdx, t.a, t.b, adj) ? t.points : -t.points * 0.35;
  let oppBest = 0;
  for (const p of s.players) {
    if (p.index === playerIdx) continue;
    oppBest = Math.max(oppBest, p.score);
  }
  return me.score + ticketValue * 0.9 + me.trains * 0.25 - oppBest * 0.7;
}
