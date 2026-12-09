import test from "node:test";
import assert from "node:assert/strict";

import { CITIES, ROUTES, TICKETS } from "../src/engine/map.js";
import { TICKETS_USA, VARIANTS } from "../src/engine/tickets.js";
import {
  ACTION_COUNT, A_KEEP, actionToIndex, applyAction, canClaim, createGame,
  indexToAction, isTerminal, legalActions, paymentFor, ACTION_COUNT as N,
} from "../src/engine/game.js";
import { OBS_SIZE, encodeObservation, encodeActionMask } from "../src/engine/encode.js";
import { MAX_PLAYERS } from "../src/engine/constants.js";
import { CARD_TYPES, LOCO, START_HAND, START_TRAINS } from "../src/engine/constants.js";

function rngFactory(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function cardCount(s) {
  let n = s.deck.length + s.discard.length + s.faceUp.length;
  for (const p of s.players) n += p.hand.reduce((a, b) => a + b, 0);
  return n;
}

function playRandom(seed, numPlayers, variant = "usa") {
  const rng = rngFactory(seed);
  let s = createGame({ numPlayers, seed, variant });
  let guard = 0;
  while (!isTerminal(s)) {
    if (guard++ > 5000) throw new Error("game did not terminate");
    const acts = legalActions(s);
    assert.ok(acts.length > 0, `no legal actions in phase ${s.phase}`);
    s = applyAction(s, acts[Math.floor(rng() * acts.length)]);
    assert.equal(cardCount(s), 110, "train cards must be conserved");
    for (const p of s.players) {
      assert.ok(p.trains >= 0 && p.trains <= START_TRAINS);
      assert.ok(p.hand.every((c) => c >= 0));
    }
  }
  assert.equal(s.phase, "gameover");
  assert.ok(s.results.length === numPlayers);
  return s;
}

test("board data is complete", () => {
  assert.equal(CITIES.length, 36);
  assert.equal(ROUTES.length, 100);
  assert.equal(TICKETS.length, 30);
  for (const r of ROUTES) assert.ok(r.len >= 1 && r.len <= 6);
  for (const t of TICKETS) assert.ok(t.points > 0);
});

test("setup deals correct components", () => {
  const s = createGame({ numPlayers: 3, seed: 42 });
  assert.equal(s.players.length, 3);
  for (const p of s.players) {
    assert.equal(p.trains, START_TRAINS);
    assert.equal(p.hand.reduce((a, b) => a + b, 0), START_HAND);
    assert.ok(p.hand[LOCO] < 3, "starting hands never hold 3+ locomotives");
  }
  assert.equal(s.faceUp.length, 5);
  assert.ok(s.faceUp.filter((c) => c === LOCO).length < 3);
  assert.equal(s.phase, "draft");
  assert.equal(s.pendingTickets.length, 3);
  assert.equal(cardCount(s), 110);
});

test("action space is fixed and masks line up", () => {
  const s = createGame({ numPlayers: 2, seed: 7 });
  const mask = encodeActionMask(s);
  assert.equal(mask.length, ACTION_COUNT);
  assert.equal(ACTION_COUNT, 6 + ROUTES.length + 1 + 31);
  for (const a of legalActions(s)) {
    assert.equal(mask[actionToIndex(a)], 1);
    assert.deepEqual(indexToAction(actionToIndex(a)), a);
  }
  const obs = encodeObservation(s, 0);
  assert.equal(obs.length, OBS_SIZE);
  assert.ok(obs.some((x) => x !== 0));
});

test("draft requires keeping at least two tickets", () => {
  let s = createGame({ numPlayers: 2, seed: 9 });
  assert.throws(() => applyAction(s, { type: "keep", mask: 1 }), /keep enough/);
  s = applyAction(s, { type: "keep", mask: 3 });
  assert.equal(s.draftIdx, 1);
  s = applyAction(s, { type: "keep", mask: 5 });
  assert.equal(s.phase, "main");
  assert.equal(s.players[0].tickets.length, 2);
  assert.equal(s.players[1].tickets.length, 2);
});

test("random games terminate and conserve cards (2-5 players)", () => {
  for (let players = 2; players <= 5; players++) {
    for (let seed = 1; seed <= 6; seed++) {
      const s = playRandom(seed * 31 + players, players);
      for (const r of s.results) {
        assert.equal(r.total, r.routePoints + r.ticketPoints + r.bonus);
      }
    }
  }
});

test("expansion data is consistent with the base board", () => {
  // USA set matches the base ticket list (from the board data file).
  const key = (t) => `${Math.min(t.a, t.b)}-${Math.max(t.a, t.b)}-${t.points}`;
  assert.deepEqual(
    TICKETS_USA.map(key).sort(),
    TICKETS.map(key).sort(),
    "USA ticket set drifted from map.js",
  );
  const big = new Set(["Chicago", "Dallas", "Houston", "Los Angeles", "Miami", "New York", "Seattle"]);
  for (const t of VARIANTS.bigcities.tickets) {
    assert.ok(big.has(CITIES[t.a].name) || big.has(CITIES[t.b].name),
      `Big Cities ticket ${CITIES[t.a].name}-${CITIES[t.b].name} misses every hub`);
  }
  assert.equal(VARIANTS.mega.tickets.length, VARIANTS.usa.tickets.length + VARIANTS["1910"].tickets.length + 4);
});

test("variants deal the right ticket sets and counts", () => {
  const counts = { usa: 30, "1910": 35, bigcities: 35, mega: 69 };
  for (const [id, size] of Object.entries(counts)) {
    const s = createGame({ numPlayers: 2, seed: 5, variant: id });
    assert.equal(s.variant, id);
    assert.equal(s.rules.tickets.length, size);
    assert.equal(s.pendingTickets.length, s.rules.deal);
    assert.equal(s.draftHands.reduce((a, h) => a + h.length, 0), s.rules.deal * 2);
    // Every dealt ticket comes from the variant pool.
    const pool = new Set(VARIANTS[id].tickets.map((t) => `${t.a}-${t.b}`));
    for (const h of s.draftHands) for (const t of h) assert.ok(pool.has(`${t.a}-${t.b}`));
  }
});

test("Mega opens with 5 tickets and requires keeping 3", () => {
  let s = createGame({ numPlayers: 2, seed: 8, variant: "mega" });
  assert.equal(s.pendingTickets.length, 5);
  assert.throws(() => applyAction(s, { type: "keep", mask: 3 }), /keep enough/);
  s = applyAction(s, { type: "keep", mask: 7 });
  assert.equal(s.players[0].tickets.length, 3);
  assert.equal(s.draftIdx, 1);
  // Unkept tickets go under the deck, not out of the game.
  assert.equal(s.ticketDeck.length, 69 - 10 + 2);
});

test("1910 awards Globetrotter instead of the longest-route bonus", () => {
  const s = playRandom(4242, 2, "1910");
  assert.ok(s.results.every((r) => r.longestBonus === 0));
  const most = Math.max(...s.results.map((r) => r.completedCount));
  assert.ok(s.results.every((r) => r.globetrotterBonus === (r.completedCount === most && most > 0 ? 15 : 0)));
  for (const r of s.results) assert.equal(r.total, r.routePoints + r.ticketPoints + r.bonus);
});

test("Big Cities and Mega play full games", () => {
  for (const variant of ["bigcities", "mega"]) {
    const s = playRandom(999, 3, variant);
    assert.equal(s.variant, variant);
    for (const r of s.results) assert.equal(r.total, r.routePoints + r.ticketPoints + r.bonus);
  }
});

test("double routes are single-use in 2-3 player games", () => {
  const s = createGame({ numPlayers: 2, seed: 3 });
  // Find a double route pair (e.g. two entries with identical endpoints).
  let pair = null;
  for (let i = 0; i < ROUTES.length && !pair; i++) {
    for (let j = i + 1; j < ROUTES.length; j++) {
      if (ROUTES[i].a === ROUTES[j].a && ROUTES[i].b === ROUTES[j].b) { pair = [i, j]; break; }
    }
  }
  assert.ok(pair, "board has double routes");
  s.phase = "main";
  s.players[0].hand = new Array(CARD_TYPES).fill(12);
  s.claimed[pair[0]] = 1;
  assert.equal(canClaim(s, 0, pair[1]), false);
  s.numPlayers = 4;
  assert.equal(canClaim(s, 0, pair[1]), true);
});

test("claiming spends cards and scores points", () => {
  let s = createGame({ numPlayers: 2, seed: 11 });
  s = applyAction(s, { type: "keep", mask: 3 });
  s = applyAction(s, { type: "keep", mask: 3 });
  const idx = ROUTES.findIndex((r) => r.len <= 4);
  const route = ROUTES[idx];
  const colorIdx = route.color === "gray" ? 0 : ["red", "orange", "yellow", "green", "blue", "purple", "black", "white"].indexOf(route.color);
  s.players[0].hand = new Array(CARD_TYPES).fill(0);
  s.players[0].hand[colorIdx] = route.len;
  const before = { trains: s.players[0].trains, score: s.players[0].score, hand: s.players[0].hand[colorIdx] };
  s = applyAction(s, { type: "route", route: idx });
  assert.equal(s.claimed[idx], 0);
  assert.equal(s.players[0].hand[colorIdx], before.hand - route.len);
  assert.equal(s.players[0].trains, before.trains - route.len);
  assert.ok(s.players[0].score > before.score);
});

test("game ends with a proper final round when trains run low", () => {
  const s = playRandom(1234, 2);
  assert.ok(s.endTriggered);
  assert.ok(s.results.every((r) => r.longest >= 0));
});

test("ticket set (variant) is an explicit model input", () => {
  const variantOffset = 5 + MAX_PLAYERS * 4 + 5;
  const seen = new Map();
  for (const [i, variant] of ["usa", "1910", "bigcities", "mega"].entries()) {
    const s = createGame({ numPlayers: 2, seed: 5, variant });
    const obs = encodeObservation(s, 0);
    assert.equal(obs.length, OBS_SIZE);
    assert.equal(obs[variantOffset + i], 1, `${variant} one-hot`);
    for (let k = 0; k < 4; k++) if (k !== i) assert.equal(obs[variantOffset + k], 0);
    const key = Array.from(obs.slice(variantOffset, variantOffset + 4)).join("");
    seen.set(key, variant);
  }
  assert.equal(seen.size, 4, "all four ticket sets produce distinct inputs");
});

test("player count is an explicit model input", () => {
  const countOffset = 5 + MAX_PLAYERS * 4 + 5 + 4;
  for (let n = 2; n <= 5; n++) {
    const s = createGame({ numPlayers: n, seed: 4, variant: "usa" });
    const obs = encodeObservation(s, 0);
    assert.equal(obs[countOffset + (n - 2)], 1, `${n} players one-hot`);
    for (let k = 0; k < 4; k++) if (k !== n - 2) assert.equal(obs[countOffset + k], 0);
  }
});

test("observation layout is exactly OBS_SIZE (no shifted features)", () => {
  const s = createGame({ numPlayers: 2, seed: 3, variant: "usa" });
  const obs = encodeObservation(s, 0);
  // Last block is the pending-ticket slots; in a main-phase state it is zero
  // but writing beyond the buffer used to drop one value. Recompute the
  // expected size from the constants and check the final slot is addressable.
  assert.equal(obs.length, OBS_SIZE);
  assert.ok(Number.isFinite(obs[OBS_SIZE - 1]));
});
