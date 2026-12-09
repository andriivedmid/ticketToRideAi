import test from "node:test";
import assert from "node:assert/strict";

import {
  applyAction, createGame, indexToAction, isTerminal, legalActions, ticketStatus,
} from "../src/engine/game.js";
import {
  determinize, informationState, scenarioFromState, stateFromJSON, stateFromScenario,
  stateToJSON, validateState,
} from "../src/engine/scenario.js";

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

function cardTotal(s) {
  return s.deck.length + s.discard.length + s.faceUp.length
    + s.players.reduce((a, p) => a + p.hand.reduce((x, y) => x + y, 0), 0);
}

function started(variant = "usa", players = 3, seed = 11) {
  let s = createGame({ numPlayers: players, seed, variant });
  while (s.phase === "draft") {
    s = applyAction(s, { type: "keep", mask: (1 << s.rules.keepMin) - 1 });
  }
  return s;
}

function playABit(s, rng, steps = 24) {
  for (let i = 0; i < steps && !isTerminal(s); i++) {
    const acts = legalActions(s);
    if (!acts.length) break;
    s = applyAction(s, acts[Math.floor(rng() * acts.length)]);
  }
  return s;
}

test("full state survives a JSON round trip and keeps playing identically", () => {
  const rng = rngFactory(3);
  let s = playABit(started("usa", 3, 7), rng, 18);
  const json = stateToJSON(s);
  const restored = stateFromJSON(json);

  assert.equal(restored.variant, s.variant);
  assert.equal(restored.current, s.current);
  assert.equal(restored.phase, s.phase);
  assert.equal(restored.deck.length, s.deck.length);
  assert.deepEqual(restored.claimed, s.claimed);
  assert.deepEqual(restored.players.map((p) => p.hand), s.players.map((p) => p.hand));
  assert.deepEqual(validateState(restored), []);

  // Same action on both copies -> same observable result.
  const action = legalActions(s)[0];
  const a = applyAction(s, action);
  const b = applyAction(restored, action);
  assert.deepEqual(a.claimed, b.claimed);
  assert.deepEqual(a.players.map((p) => p.hand), b.players.map((p) => p.hand));
  assert.equal(a.current, b.current);
  assert.equal(a.deck.length, b.deck.length);
});

test("scenario hides hidden information and preserves what the viewer knows", () => {
  const rng = rngFactory(21);
  const s = playABit(started("mega", 4, 21), rng, 22);
  const sc = scenarioFromState(s, 0, { reveal: false });

  assert.equal(sc.players[0].hand.red ?? 0, s.players[0].hand[0]);
  assert.equal(typeof sc.players[1].hand, "object");
  assert.ok(!("red" in sc.players[1].hand) || sc.players[1].hand.count !== undefined);
  assert.equal(typeof sc.deck.count, "number");

  const rebuilt = stateFromScenario(sc, rngFactory(99));
  assert.equal(cardTotal(rebuilt), 110);
  assert.deepEqual(rebuilt.claimed, s.claimed);
  assert.deepEqual(rebuilt.faceUp, s.faceUp);
  assert.deepEqual(rebuilt.players[0].hand, s.players[0].hand);
  assert.deepEqual(rebuilt.players[0].tickets, s.players[0].tickets);
  for (let i = 1; i < s.numPlayers; i++) {
    assert.equal(
      rebuilt.players[i].hand.reduce((a, b) => a + b, 0),
      s.players[i].hand.reduce((a, b) => a + b, 0),
    );
    assert.equal(rebuilt.players[i].tickets.length, s.players[i].tickets.length);
  }
  assert.equal(rebuilt.deck.length, s.deck.length);
  assert.equal(rebuilt.ticketDeck.length, s.ticketDeck.length);
  assert.equal(validateState(rebuilt).length, 0);
  assert.ok(legalActions(rebuilt).length > 0);
});

test("revealed scenarios reproduce the exact position", () => {
  const rng = rngFactory(55);
  const s = playABit(started("1910", 2, 55), rng, 10);
  const sc = scenarioFromState(s, 0, { reveal: true });
  const rebuilt = stateFromScenario(sc, rngFactory(1));
  assert.deepEqual(rebuilt.deck, s.deck);
  assert.deepEqual(rebuilt.discard, s.discard);
  assert.deepEqual(rebuilt.players.map((p) => p.hand), s.players.map((p) => p.hand));
  assert.deepEqual(rebuilt.players.map((p) => p.tickets), s.players.map((p) => p.tickets));
  assert.deepEqual(rebuilt.ticketDeck, s.ticketDeck);
  assert.deepEqual(rebuilt.claimed, s.claimed);
});

test("authoring a position from named parts infers the rest of the deck", () => {
  const s = stateFromScenario({
    variant: "usa",
    viewer: 0,
    current: 0,
    phase: "main",
    players: [
      {
        name: "You", trains: 30, score: 20,
        hand: { red: 3, loco: 1 },
        tickets: [{ from: "Boston", to: "Miami", points: 12 }],
      },
      { name: "Ada", trains: 28, score: 25, hand: { count: 5 }, tickets: { count: 2 } },
    ],
    claimed: [{ from: "New York", to: "Boston", color: "yellow", owner: 0 }],
    faceUp: ["red", "blue", "loco", "white", "black"],
  }, rngFactory(4));

  assert.equal(cardTotal(s), 110);
  assert.equal(s.deck.length, 110 - 9 - 5);
  assert.equal(s.players[0].tickets.length, 1);
  assert.equal(s.players[1].tickets.length, 2);
  assert.equal(s.ticketDeck.length, 30 - 1 - 2);
  assert.equal(s.claimed.filter((o) => o >= 0).length, 1);
  assert.ok(legalActions(s).length > 0);
});

test("invalid scenarios fail with a useful message", () => {
  const base = {
    variant: "usa",
    players: [
      { name: "A", hand: { red: 2 }, tickets: [] },
      { name: "B", hand: { count: 2 }, tickets: { count: 1 } },
    ],
    deck: { count: 3 },
  };
  assert.throws(() => stateFromScenario(base, rngFactory(1)), /cards don't add up/);
  assert.throws(
    () => stateFromScenario({
      ...base,
      deck: undefined,
      players: [
        { name: "A", hand: { red: 2 }, tickets: [{ from: "Boston", to: "Miami", points: 99 }] },
        { name: "B", hand: { count: 2 }, tickets: { count: 1 } },
      ],
    }, rngFactory(1)),
    /is worth 12/,
  );
  assert.throws(
    () => stateFromScenario({
      variant: "usa",
      players: [
        { name: "A", hand: { count: 0 }, tickets: [] },
        { name: "B", hand: { count: 0 }, tickets: { count: 1 } },
      ],
      claimed: [{ from: "Boston", to: "Seattle", owner: 0 }],
    }, rngFactory(1)),
    /no .* route/,
  );
});

test("informationState exposes the viewer's knowledge and nothing else", () => {
  const rng = rngFactory(77);
  const s = playABit(started("usa", 4, 77), rng, 20);
  const info = informationState(s, 1);
  assert.equal(info.viewer, 1);
  assert.deepEqual(info.private.hand, s.players[1].hand);
  assert.deepEqual(info.private.tickets, s.players[1].tickets);
  assert.equal(info.public.players[0].handCount, s.players[0].hand.reduce((a, b) => a + b, 0));
  assert.ok(!("hand" in info.public.players[0]));
  assert.equal(info.unknown.cardTotal, s.deck.length + s.discard.length
    + s.players.filter((_, i) => i !== 1).reduce((a, p) => a + p.hand.reduce((x, y) => x + y, 0), 0));
});

test("determinization keeps knowledge public data and card counts", () => {
  const rng = rngFactory(123);
  const s = playABit(started("bigcities", 4, 123), rng, 26);
  const before = informationState(s, 2);
  const d1 = determinize(s, 2, rngFactory(1));
  const d2 = determinize(s, 2, rngFactory(2));

  for (const d of [d1, d2]) {
    assert.equal(cardTotal(d), 110);
    assert.deepEqual(d.claimed, s.claimed);
    assert.deepEqual(d.faceUp, s.faceUp);
    assert.deepEqual(d.players[2].hand, s.players[2].hand);
    assert.deepEqual(d.players[2].tickets, s.players[2].tickets);
    assert.equal(d.deck.length, s.deck.length);
    assert.equal(d.discard.length, s.discard.length);
    assert.equal(d.ticketDeck.length, s.ticketDeck.length);
    for (let i = 0; i < s.numPlayers; i++) {
      assert.equal(d.players[i].tickets.length, s.players[i].tickets.length);
    }
    const after = informationState(d, 2);
    assert.deepEqual(after.public, before.public);
    assert.deepEqual(after.private, before.private);
  }
  assert.notDeepEqual(d1.deck, d2.deck, "two determinizations should not share deck order");
});

test("ticket status survives a scenario round trip", () => {
  const rng = rngFactory(202);
  const s = playABit(started("usa", 2, 202), rng, 30);
  const rebuilt = stateFromScenario(scenarioFromState(s, 0), rngFactory(202));
  const a = ticketStatus(s, 0).map((t) => t.completed);
  const b = ticketStatus(rebuilt, 0).map((t) => t.completed);
  assert.deepEqual(b, a);
});
