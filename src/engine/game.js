// Pure, deterministic rules engine for Ticket to Ride (USA + 1910 variants).
//
// The engine is the single source of truth for the browser UI *and* for AI
// self-play. Every action is applied to a cloned state, so callers can branch,
// search or record trajectories without defensive copying.
//
// Hidden information (other hands, deck order, ticket deck) lives in the state
// too. `encode.js` decides what a policy is allowed to see.

import { CITIES, ROUTES } from "./map.js";
import {
  COLORS, LOCO, CARD_TYPES, COLOR_INDEX, ROUTE_POINTS, START_TRAINS,
  TRAIN_CARDS_PER_COLOR, LOCOMOTIVES, START_HAND,
  KEEP_ACTION_COUNT, PLAYER_COLORS, PLAYER_NAMES, GRAY,
} from "./constants.js";
import { VARIANTS } from "./tickets.js";

/* ------------------------------------------------------------------ */
/* Action space (fixed size, independent of state)                     */
/* ------------------------------------------------------------------ */

export const A_FACEUP = 0;                       // +0..4 face-up slot
export const A_DECK = 5;                         // blind draw
export const A_CLAIM = 6;                        // + route index
export const A_TICKETS = A_CLAIM + ROUTES.length; // draw destination tickets
export const A_KEEP = A_TICKETS + 1;             // + (mask-1), mask 1..31
export const ACTION_COUNT = A_KEEP + KEEP_ACTION_COUNT;

export function actionToIndex(a) {
  switch (a.type) {
    case "faceUp": return A_FACEUP + a.slot;
    case "deck": return A_DECK;
    case "route": return A_CLAIM + a.route;
    case "tickets": return A_TICKETS;
    case "keep": return A_KEEP + (a.mask - 1);
    default: throw new Error(`unknown action ${a.type}`);
  }
}

export function indexToAction(i) {
  if (i < A_DECK) return { type: "faceUp", slot: i };
  if (i === A_DECK) return { type: "deck" };
  if (i < A_TICKETS) return { type: "route", route: i - A_CLAIM };
  if (i === A_TICKETS) return { type: "tickets" };
  return { type: "keep", mask: i - A_KEEP + 1 };
}

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

export function nextFloat(s) {
  s.rngState = (s.rngState + 0x6d2b79f5) >>> 0;
  let t = s.rngState;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

export function shuffle(arr, s) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(nextFloat(s) * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function popcount(n) {
  let c = 0;
  while (n) { c += n & 1; n >>= 1; }
  return c;
}

// Routes that share the same unordered city pair are double routes.
const PAIR_KEY = ROUTES.map((r) => `${Math.min(r.a, r.b)}-${Math.max(r.a, r.b)}`);
const PARALLEL = ROUTES.map((_, i) => {
  const out = [];
  for (let j = 0; j < ROUTES.length; j++) {
    if (j !== i && PAIR_KEY[j] === PAIR_KEY[i]) out.push(j);
  }
  return out;
});
export { PARALLEL };

/* ------------------------------------------------------------------ */
/* Deck factory                                                        */
/* ------------------------------------------------------------------ */

function buildTrainDeck() {
  const deck = [];
  for (let c = 0; c < COLORS.length; c++) {
    for (let i = 0; i < TRAIN_CARDS_PER_COLOR; i++) deck.push(c);
  }
  for (let i = 0; i < LOCOMOTIVES; i++) deck.push(LOCO);
  return deck;
}

function drawCard(s) {
  if (s.deck.length === 0) {
    if (s.discard.length === 0) return null;
    s.deck = s.discard;
    s.discard = [];
    shuffle(s.deck, s);
  }
  return s.deck.pop();
}

function refillFaceUp(s) {
  while (s.faceUp.length < 5) {
    const c = drawCard(s);
    if (c === null) break;
    s.faceUp.push(c);
  }
  // Three or more face-up locomotives: discard the row and deal a new one.
  let guard = 0;
  while (s.faceUp.filter((c) => c === LOCO).length >= 3 && guard++ < 12) {
    s.discard.push(...s.faceUp);
    s.faceUp.length = 0;
    while (s.faceUp.length < 5) {
      const c = drawCard(s);
      if (c === null) break;
      s.faceUp.push(c);
    }
  }
}

/* ------------------------------------------------------------------ */
/* Game creation                                                       */
/* ------------------------------------------------------------------ */

export function createGame(opts = {}) {
  const numPlayers = Math.max(2, Math.min(5, opts.numPlayers ?? 2));
  const seed = (opts.seed ?? (Date.now() >>> 0)) >>> 0;
  const variant = VARIANTS[opts.variant] ? opts.variant : "usa";
  const rules = VARIANTS[variant];
  const s = {
    version: 1,
    seed,
    rngState: seed >>> 0,
    numPlayers,
    variant,
    rules,
    players: [],
    current: 0,
    phase: "draft",          // draft | main | drawing | tickets | gameover
    draftIdx: 0,
    deck: [],
    discard: [],
    faceUp: [],
    ticketDeck: [],
    claimed: new Array(ROUTES.length).fill(-1),
    draftHands: [],
    pendingTickets: null,
    drawn: 0,
    turn: 0,
    endTriggered: false,
    remainingTurns: 0,
    log: [],
    results: null,
  };

  s.deck = shuffle(buildTrainDeck(), s);

  for (let i = 0; i < numPlayers; i++) {
    // Official mulligan: redraw a starting hand containing 3+ locomotives.
    let hand;
    let guard = 0;
    do {
      hand = new Array(CARD_TYPES).fill(0);
      for (let k = 0; k < START_HAND; k++) {
        const c = drawCard(s);
        if (c === null) break;
        hand[c]++;
      }
      if (hand[LOCO] < 3) break;
      for (let k = 0; k < CARD_TYPES; k++) s.discard.push(...Array(hand[k]).fill(k));
      guard++;
    } while (guard < 8);

    s.players.push({
      index: i,
      name: opts.names?.[i] ?? `${PLAYER_NAMES[i]} Line`,
      isAI: opts.isAI?.[i] ?? true,
      color: PLAYER_COLORS[i],
      trains: START_TRAINS,
      score: 0,
      hand,
      tickets: [],
    });
  }

  for (let i = 0; i < 5; i++) {
    const c = drawCard(s);
    if (c !== null) s.faceUp.push(c);
  }
  refillFaceUp(s);

  const ticketPool = shuffle(rules.tickets.map((t) => ({ ...t })), s);
  s.draftHands = s.players.map(() => ticketPool.splice(0, rules.deal));
  s.ticketDeck = ticketPool;

  s.pendingTickets = s.draftHands[0];
  log(s, "draft", `${rules.name}: each player keeps at least ${rules.keepMin} of ${rules.deal} tickets.`);
  return s;
}

/* ------------------------------------------------------------------ */
/* Clone                                                               */
/* ------------------------------------------------------------------ */

export function cloneState(s) {
  return {
    ...s,
    players: s.players.map((p) => ({
      ...p,
      hand: p.hand.slice(),
      tickets: p.tickets.map((t) => ({ ...t })),
    })),
    deck: s.deck.slice(),
    discard: s.discard.slice(),
    faceUp: s.faceUp.slice(),
    ticketDeck: s.ticketDeck.slice(),
    claimed: s.claimed.slice(),
    draftHands: s.draftHands.map((h) => h.map((t) => ({ ...t }))),
    pendingTickets: s.pendingTickets ? s.pendingTickets.map((t) => ({ ...t })) : null,
    log: s.log.slice(-120),
  };
}

/* ------------------------------------------------------------------ */
/* Queries                                                             */
/* ------------------------------------------------------------------ */

function log(s, kind, msg, player = s.current) {
  s.log.push({ kind, msg, player, turn: s.turn });
}

export function currentPlayer(s) {
  return s.players[s.current];
}

export function routeLabel(i) {
  const r = ROUTES[i];
  return `${CITIES[r.a].name} – ${CITIES[r.b].name}`;
}

export function paymentFor(s, playerIdx, routeIdx) {
  const p = s.players[playerIdx];
  const route = ROUTES[routeIdx];
  const hand = p.hand;
  if (route.color === GRAY) {
    // Gray routes accept any single colour; spend the colour we hold most of.
    let best = -1;
    let bestColor = 0;
    for (let c = 0; c < COLORS.length; c++) {
      const use = Math.min(hand[c], route.len);
      if (hand[c] + hand[LOCO] >= route.len && use > best) { best = use; bestColor = c; }
    }
    if (best < 0) return null;
    return { color: bestColor, colorCards: best, locos: route.len - best };
  }
  const c = COLOR_INDEX[route.color];
  if (hand[c] + hand[LOCO] < route.len) return null;
  const colorCards = Math.min(hand[c], route.len);
  return { color: c, colorCards, locos: route.len - colorCards };
}

export function canClaim(s, playerIdx, routeIdx) {
  const p = s.players[playerIdx];
  const route = ROUTES[routeIdx];
  if (routeIdx < 0 || routeIdx >= ROUTES.length) return false;
  if (s.claimed[routeIdx] !== -1) return false;
  if (p.trains < route.len) return false;
  // With 2-3 players only one route of a double may be used.
  if (s.numPlayers <= 3) {
    for (const j of PARALLEL[routeIdx]) {
      if (s.claimed[j] !== -1) return false;
    }
  }
  return paymentFor(s, playerIdx, routeIdx) !== null;
}

export function legalActions(s) {
  const out = [];
  if (s.phase === "gameover") return out;

  if (s.phase === "draft" || s.phase === "tickets") {
    const pending = s.pendingTickets ?? [];
    const min = s.phase === "draft" ? s.rules.keepMin : s.rules.keepDrawMin;
    const limit = 1 << pending.length;
    for (let mask = 1; mask < limit; mask++) {
      if (popcount(mask) >= min) out.push({ type: "keep", mask });
    }
    return out;
  }

  if (s.phase === "main") {
    for (let r = 0; r < ROUTES.length; r++) {
      if (canClaim(s, s.current, r)) out.push({ type: "route", route: r });
    }
    if (s.ticketDeck.length > 0) out.push({ type: "tickets" });
  }

  for (let i = 0; i < s.faceUp.length; i++) {
    // A face-up locomotive is the only card you may draw that turn.
    if (s.drawn === 0 || s.faceUp[i] !== LOCO) out.push({ type: "faceUp", slot: i });
  }
  if (s.deck.length > 0 || s.discard.length > 0) out.push({ type: "deck" });
  return out;
}

export function actionMask(s) {
  const mask = new Uint8Array(ACTION_COUNT);
  for (const a of legalActions(s)) mask[actionToIndex(a)] = 1;
  return mask;
}

/* ------------------------------------------------------------------ */
/* Connectivity                                                        */
/* ------------------------------------------------------------------ */

export function playerAdjacency(s, playerIdx) {
  const adj = Array.from({ length: CITIES.length }, () => []);
  for (let i = 0; i < ROUTES.length; i++) {
    if (s.claimed[i] !== playerIdx) continue;
    adj[ROUTES[i].a].push(ROUTES[i].b);
    adj[ROUTES[i].b].push(ROUTES[i].a);
  }
  return adj;
}

export function isConnected(s, playerIdx, a, b, adj = playerAdjacency(s, playerIdx)) {
  if (a === b) return true;
  const seen = new Uint8Array(CITIES.length);
  const stack = [a];
  seen[a] = 1;
  while (stack.length) {
    const c = stack.pop();
    if (c === b) return true;
    for (const n of adj[c]) {
      if (!seen[n]) { seen[n] = 1; stack.push(n); }
    }
  }
  return false;
}

// Longest continuous path of train cars for a player, using each route once.
// The board is sparse (<=45 claimed routes) so an edge-DFS is fast in practice.
export function longestTrail(s, playerIdx, expansionCap = 4_000_000) {
  const adj = Array.from({ length: CITIES.length }, () => []);
  for (let i = 0; i < ROUTES.length; i++) {
    if (s.claimed[i] !== playerIdx) continue;
    const r = ROUTES[i];
    adj[r.a].push([r.b, r.len, i]);
    adj[r.b].push([r.a, r.len, i]);
  }
  const used = new Uint8Array(ROUTES.length);
  let best = 0;
  let expansions = 0;
  let aborted = false;

  function dfs(city, depth) {
    if (depth > best) best = depth;
    if (aborted) return;
    if (++expansions > expansionCap) { aborted = true; return; }
    for (const [to, len, id] of adj[city]) {
      if (used[id]) continue;
      used[id] = 1;
      dfs(to, depth + len);
      used[id] = 0;
      if (aborted) return;
    }
  }

  for (let c = 0; c < CITIES.length; c++) {
    if (adj[c].length === 0) continue;
    dfs(c, 0);
    if (aborted) break;
  }
  return best;
}

export function ticketStatus(s, playerIdx, adj = playerAdjacency(s, playerIdx)) {
  return s.players[playerIdx].tickets.map((t) => ({
    ...t,
    completed: isConnected(s, playerIdx, t.a, t.b, adj),
  }));
}

/* ------------------------------------------------------------------ */
/* Turn flow                                                           */
/* ------------------------------------------------------------------ */

function finishGame(s) {
  const results = [];
  let maxLongest = 0;
  for (let i = 0; i < s.numPlayers; i++) {
    const p = s.players[i];
    const adj = playerAdjacency(s, i);
    let ticketPoints = 0;
    let completedCount = 0;
    const completed = p.tickets.map((t) => {
      const ok = isConnected(s, i, t.a, t.b, adj);
      if (ok) completedCount++;
      ticketPoints += ok ? t.points : -t.points;
      return ok;
    });
    const longest = longestTrail(s, i);
    maxLongest = Math.max(maxLongest, longest);
    results.push({
      player: i,
      routePoints: p.score,
      ticketPoints,
      ticketsTotal: p.tickets.length,
      completedCount,
      longest,
      longestBonus: 0,
      globetrotterBonus: 0,
      bonus: 0,
      total: p.score + ticketPoints,
      completed,
    });
  }
  const rules = s.rules ?? VARIANTS.usa;
  if (rules.longestBonus && maxLongest > 0) {
    for (const r of results) {
      if (r.longest === maxLongest) { r.longestBonus = 10; r.total += 10; }
    }
  }
  if (rules.globetrotterBonus) {
    const maxCompleted = Math.max(...results.map((r) => r.completedCount));
    if (maxCompleted > 0) {
      for (const r of results) {
        if (r.completedCount === maxCompleted) { r.globetrotterBonus = 15; r.total += 15; }
      }
    }
  }
  for (const r of results) r.bonus = r.longestBonus + r.globetrotterBonus;
  let bestTotal = -Infinity;
  for (const r of results) bestTotal = Math.max(bestTotal, r.total);
  s.results = results;
  s.winner = results.filter((r) => r.total === bestTotal).map((r) => r.player);
  s.phase = "gameover";
  log(s, "end", `Game over. Winner: ${s.winner.map((i) => s.players[i].name).join(", ")}.`);
}

function endTurn(s, depth = 0) {
  const p = s.players[s.current];
  const wasTriggered = s.endTriggered;
  if (!wasTriggered && p.trains <= 2) {
    s.endTriggered = true;
    s.remainingTurns = s.numPlayers - 1;
    log(s, "end", `${p.name} is down to ${p.trains} trains — final round.`, s.current);
  }
  s.current = (s.current + 1) % s.numPlayers;
  s.drawn = 0;
  s.phase = "main";
  s.pendingTickets = null;
  s.turn++;
  if (wasTriggered) {
    s.remainingTurns--;
    if (s.remainingTurns <= 0) { finishGame(s); return; }
  }
  ensureProgress(s, depth + 1);
}

// If a player has no legal action (e.g. only the drawing half of a turn is
// left but deck, discard and face-up row are empty), their turn ends.
// `depth` stops the chain when every remaining player is stuck.
export function ensureProgress(s, depth = 0) {
  if (depth > s.numPlayers + 2) return;
  if (s.phase === "main" || s.phase === "drawing") {
    if (legalActions(s).length === 0) endTurn(s, depth);
  }
}

/* ------------------------------------------------------------------ */
/* Action application                                                  */
/* ------------------------------------------------------------------ */

export function applyAction(state, action) {
  const s = cloneState(state);
  applyActionInPlace(s, action);
  return s;
}

export function applyActionInPlace(s, action) {
  if (s.phase === "gameover") throw new Error("game is over");
  const actor = s.phase === "draft" ? s.draftIdx : s.current;
  const p = s.players[actor];

  switch (action.type) {
    case "faceUp": {
      const card = s.faceUp[action.slot];
      if (card === undefined) throw new Error("bad face-up slot");
      if (s.drawn > 0 && card === LOCO) throw new Error("loco can only be the first draw");
      s.faceUp.splice(action.slot, 1);
      p.hand[card]++;
      log(s, "draw", `${p.name} takes a ${card === LOCO ? "locomotive" : COLORS[card]} card.`, actor);
      refillFaceUp(s);
      if (card === LOCO) { endTurn(s); }
      else {
        s.drawn++;
        if (s.drawn >= 2) endTurn(s); else s.phase = "drawing";
      }
      break;
    }
    case "deck": {
      const card = drawCard(s);
      if (card === null) throw new Error("deck empty");
      p.hand[card]++;
      log(s, "draw", `${p.name} draws blind.`, actor);
      s.drawn++;
      if (s.drawn >= 2) endTurn(s); else s.phase = "drawing";
      break;
    }
    case "route": {
      const r = action.route;
      if (!canClaim(s, actor, r)) throw new Error("cannot claim route");
      const route = ROUTES[r];
      const pay = paymentFor(s, actor, r);
      p.hand[pay.color] -= pay.colorCards;
      p.hand[LOCO] -= pay.locos;
      for (let k = 0; k < pay.colorCards; k++) s.discard.push(pay.color);
      for (let k = 0; k < pay.locos; k++) s.discard.push(LOCO);
      s.claimed[r] = actor;
      p.trains -= route.len;
      p.score += ROUTE_POINTS[route.len];
      log(s, "claim", `${p.name} claims ${routeLabel(r)} (${route.len}, ${route.color}) +${ROUTE_POINTS[route.len]}.`, actor);
      endTurn(s);
      break;
    }
    case "tickets": {
      if (s.phase !== "main" || s.ticketDeck.length === 0) throw new Error("cannot draw tickets");
      const n = Math.min(s.rules.drawCount, s.ticketDeck.length);
      s.pendingTickets = s.ticketDeck.splice(0, n).map((t) => ({ ...t }));
      s.phase = "tickets";
      log(s, "tickets", `${p.name} draws ${n} destination tickets.`, actor);
      break;
    }
    case "keep": {
      const pending = s.pendingTickets ?? [];
      const mask = action.mask;
      if (mask <= 0 || mask >= (1 << pending.length)) throw new Error("bad ticket mask");
      const min = s.phase === "draft" ? s.rules.keepMin : s.rules.keepDrawMin;
      if (popcount(mask) < min) throw new Error("must keep enough tickets");
      const kept = [];
      for (let i = 0; i < pending.length; i++) {
        if (mask & (1 << i)) kept.push(pending[i]);
        // Returned tickets go under the deck, as in the official rules.
        else s.ticketDeck.push(pending[i]);
      }
      p.tickets.push(...kept.map((t) => ({ ...t })));
      log(s, "tickets", `${p.name} keeps ${kept.length} destination ticket(s).`, actor);

      if (s.phase === "draft") {
        s.draftIdx++;
        if (s.draftIdx >= s.numPlayers) {
          s.phase = "main";
          s.pendingTickets = null;
          s.draftHands = [];
          log(s, "start", "All tickets chosen — the game begins.", actor);
          ensureProgress(s);
        } else {
          s.pendingTickets = s.draftHands[s.draftIdx];
        }
      } else {
        endTurn(s);
      }
      break;
    }
    default:
      throw new Error(`unknown action ${action.type}`);
  }

  if (s.phase !== "gameover") ensureProgress(s);
}

export function isTerminal(s) {
  return s.phase === "gameover";
}

// Reward from `playerIdx`'s perspective, roughly in [-1, 1].
export function rewardFor(s, playerIdx) {
  if (!s.results) return 0;
  const me = s.results[playerIdx];
  const ranked = [...s.results].sort((a, b) => b.total - a.total);
  const place = ranked.findIndex((r) => r.player === playerIdx);
  if (s.winner.length > 1 && s.winner.includes(playerIdx)) return 0;
  return place === 0 ? 1 : -1;
}
