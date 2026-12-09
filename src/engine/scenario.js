// Scenario / state authoring and imperfect-information utilities.
//
// Two representations are supported:
//
//   full state   every card, ticket, deck order and hand is concrete. Used for
//                save files, replays and "set the exact position" editing.
//
//   scenario     the board and known information are exact; hidden zones are
//                given as counts (with optional known subsets). Applying a
//                scenario samples concrete hidden cards/tickets from the pool
//                of everything that is not known. This is how you author an
//                information set: "I know this board, my hand and the counts,
//                but not who holds which of the remaining cards."
//
// `determinize()` resamples every hidden zone from an existing state while
// keeping the viewer's knowledge and all public information fixed.

import { CITIES, ROUTES, CITY_INDEX } from "./map.js";
import { COLORS, LOCO, CARD_TYPES, START_TRAINS } from "./constants.js";
import { VARIANTS } from "./tickets.js";
import { PARALLEL, cloneState } from "./game.js";

const FULL_CARDS = (() => {
  const counts = new Array(CARD_TYPES).fill(0);
  for (let c = 0; c < COLORS.length; c++) counts[c] = 12;
  counts[LOCO] = 14;
  return counts;
})();

const CARD_ALIASES = new Map([
  ["loco", LOCO], ["locomotive", LOCO], ["locomotives", LOCO], ["wild", LOCO],
]);

const CITY_ALIASES = new Map([
  ["montréal", "Montreal"],
  ["st. louis", "Saint Louis"],
  ["st louis", "Saint Louis"],
  ["sault ste. marie", "Sault St. Marie"],
]);

const PLAYER_HEX = ["#e05561", "#2ea888", "#5b6ef5", "#e2a83c", "#8e6fb8"];

/* ------------------------------------------------------------------ */
/* Parsing helpers                                                     */
/* ------------------------------------------------------------------ */

export function resolveCardId(name) {
  if (typeof name === "number") {
    if (name >= 0 && name < CARD_TYPES) return name;
    throw new Error(`card id ${name} is out of range`);
  }
  const key = String(name).trim().toLowerCase();
  if (CARD_ALIASES.has(key)) return CARD_ALIASES.get(key);
  const idx = COLORS.indexOf(key);
  if (idx < 0) throw new Error(`unknown card "${name}" (use ${COLORS.join(", ")} or loco)`);
  return idx;
}

export function resolveCityId(value) {
  if (typeof value === "number") {
    if (value >= 0 && value < CITIES.length) return value;
    throw new Error(`city index ${value} is out of range`);
  }
  const raw = String(value).trim();
  if (raw in CITY_INDEX) return CITY_INDEX[raw];
  const alias = CITY_ALIASES.get(raw.toLowerCase());
  if (alias) return CITY_INDEX[alias];
  const hit = CITIES.find((c) => c.name.toLowerCase() === raw.toLowerCase());
  if (hit) return CITY_INDEX[hit.name];
  throw new Error(`unknown city "${value}"`);
}

export function cardCountObject(hand) {
  const out = {};
  for (let c = 0; c < CARD_TYPES; c++) {
    if (hand[c]) out[c === LOCO ? "loco" : COLORS[c]] = hand[c];
  }
  return out;
}

function cardName(c) {
  return c === LOCO ? "loco" : COLORS[c];
}

function handFromCounts(obj) {
  const hand = new Array(CARD_TYPES).fill(0);
  for (const [k, v] of Object.entries(obj ?? {})) {
    const c = resolveCardId(k);
    if (!Number.isInteger(v) || v < 0) throw new Error(`hand count for ${k} must be a non-negative integer`);
    hand[c] += v;
  }
  return hand;
}

function parseHandSpec(spec) {
  if (spec == null) return { known: new Array(CARD_TYPES).fill(0), unknown: 0 };
  if (typeof spec === "number") {
    if (!Number.isInteger(spec) || spec < 0) throw new Error("hand count must be a non-negative integer");
    return { known: new Array(CARD_TYPES).fill(0), unknown: spec };
  }
  if (typeof spec !== "object") throw new Error("hand must be an object of colour counts or {count, known}");
  if ("count" in spec) {
    const unknown = spec.count;
    if (!Number.isInteger(unknown) || unknown < 0) throw new Error("hand count must be a non-negative integer");
    return { known: handFromCounts(spec.known), unknown };
  }
  return { known: handFromCounts(spec), unknown: 0 };
}

function parseZoneSpec(spec, label) {
  if (spec == null) return null;
  if (typeof spec === "number") {
    if (!Number.isInteger(spec) || spec < 0) throw new Error(`${label} count must be a non-negative integer`);
    return { cards: [], unknown: spec };
  }
  if (Array.isArray(spec)) return { cards: spec.map(resolveCardId), unknown: 0 };
  if (typeof spec !== "object") throw new Error(`${label} must be an array of cards, a count, or {count, known}`);
  const cards = (spec.known ?? spec.cards ?? []).map(resolveCardId);
  const unknown = spec.count != null ? spec.count : 0;
  if (!Number.isInteger(unknown) || unknown < 0) throw new Error(`${label} count must be a non-negative integer`);
  return { cards, unknown };
}

function parseTicket(spec, variant) {
  let a;
  let b;
  let points;
  if (typeof spec === "string") {
    const parts = spec.split(/\s*[-–|>]\s*/);
    if (parts.length !== 2) throw new Error(`ticket string "${spec}" must look like "City|City"`);
    a = resolveCityId(parts[0]);
    b = resolveCityId(parts[1]);
  } else if (spec && typeof spec === "object") {
    a = resolveCityId(spec.from ?? spec.a ?? spec[0]);
    b = resolveCityId(spec.to ?? spec.b ?? spec[1]);
    points = spec.points;
  } else {
    throw new Error("ticket must be {from, to, points} or \"City|City\"");
  }
  const base = variant.tickets.find(
    (t) => (t.a === a && t.b === b) || (t.a === b && t.b === a),
  );
  if (!base) throw new Error(`ticket ${CITIES[a].name}–${CITIES[b].name} is not in the ${variant.name} set`);
  if (points != null && points !== base.points) {
    throw new Error(`ticket ${CITIES[a].name}–${CITIES[b].name} is worth ${base.points}, not ${points}`);
  }
  return { a: base.a, b: base.b, points: base.points };
}

function parseTicketSpec(spec, variant) {
  if (spec == null) return { known: [], unknown: 0 };
  if (Array.isArray(spec)) return { known: spec.map((t) => parseTicket(t, variant)), unknown: 0 };
  if (typeof spec === "number") {
    if (!Number.isInteger(spec) || spec < 0) throw new Error("ticket count must be a non-negative integer");
    return { known: [], unknown: spec };
  }
  if (typeof spec !== "object") throw new Error("tickets must be an array, a count, or {count, known}");
  const known = (spec.known ?? []).map((t) => parseTicket(t, variant));
  const unknown = spec.count != null ? spec.count : 0;
  if (!Number.isInteger(unknown) || unknown < 0) throw new Error("ticket count must be a non-negative integer");
  return { known, unknown };
}

export function formatTicket(t) {
  return { from: CITIES[t.a].name, to: CITIES[t.b].name, points: t.points };
}

function routeSlot(i) {
  // Slot is relative to routes of the same colour on this city pair, which is
  // how resolveRouteRef() filters before indexing.
  const group = [i, ...PARALLEL[i]]
    .filter((j) => ROUTES[j].color === ROUTES[i].color)
    .sort((a, b) => a - b);
  return group.indexOf(i);
}

export function formatRoute(i) {
  const r = ROUTES[i];
  return {
    from: CITIES[r.a].name,
    to: CITIES[r.b].name,
    color: r.color,
    slot: routeSlot(i),
  };
}

export function resolveRouteRef(spec) {
  if (typeof spec === "number") {
    if (spec < 0 || spec >= ROUTES.length) throw new Error(`route index ${spec} is out of range`);
    return spec;
  }
  if (!spec || typeof spec !== "object") throw new Error("route must be an index or {from, to, color?, slot?}");
  const a = resolveCityId(spec.from ?? spec.a);
  const b = resolveCityId(spec.to ?? spec.b);
  const candidates = [];
  for (let i = 0; i < ROUTES.length; i++) {
    const r = ROUTES[i];
    if ((r.a === a && r.b === b) || (r.a === b && r.b === a)) candidates.push(i);
  }
  const filtered = spec.color ? candidates.filter((i) => ROUTES[i].color === spec.color) : candidates;
  if (filtered.length === 0) {
    throw new Error(`no ${spec.color ?? ""} route ${CITIES[a].name}–${CITIES[b].name}`.replace(/\s+–/, " –"));
  }
  const slot = spec.slot ?? 0;
  if (slot < 0 || slot >= filtered.length) {
    throw new Error(`route ${CITIES[a].name}–${CITIES[b].name} has ${filtered.length} track(s), slot ${slot} is invalid`);
  }
  return filtered[slot];
}

function shuffleWith(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function take(pool, n) {
  if (n > pool.length) throw new Error(`not enough hidden items: need ${n}, pool has ${pool.length}`);
  return pool.splice(0, n);
}

/* ------------------------------------------------------------------ */
/* Full state <-> JSON                                                 */
/* ------------------------------------------------------------------ */

export function stateToJSON(state, { logEntries = 20 } = {}) {
  const copy = JSON.parse(JSON.stringify(state));
  delete copy.rules;
  copy.log = (state.log ?? []).slice(-logEntries);
  return copy;
}

export function stateFromJSON(input) {
  const json = typeof input === "string" ? JSON.parse(input) : input;
  if (!json || !VARIANTS[json.variant]) throw new Error(`unknown variant "${json?.variant}"`);
  const s = JSON.parse(JSON.stringify(json));
  s.rules = VARIANTS[s.variant];
  s.numPlayers = s.players?.length ?? 0;
  if (!Array.isArray(s.claimed) || s.claimed.length !== ROUTES.length) {
    throw new Error("claimed must be an array with one entry per route");
  }
  s.deck ??= [];
  s.discard ??= [];
  s.faceUp ??= [];
  s.ticketDeck ??= [];
  s.draftHands ??= [];
  s.pendingTickets ??= null;
  s.log ??= [];
  s.results = null;
  s.winner = undefined;
  s.turn ??= 0;
  s.drawn ??= 0;
  s.endTriggered = !!s.endTriggered;
  s.remainingTurns ??= 0;
  s.seed ??= 1;
  s.rngState ??= s.seed;
  const errors = validateState(s);
  if (errors.length) throw new Error(errors.join("\n"));
  return s;
}

export function validateState(s) {
  const errors = [];
  const n = s.players?.length ?? 0;
  if (n < 2 || n > 5) errors.push("need 2–5 players");
  if (!VARIANTS[s.variant]) errors.push(`unknown variant ${s.variant}`);
  if (!(s.current >= 0 && s.current < n)) errors.push("current player is out of range");
  if (!["draft", "main", "drawing", "tickets", "gameover"].includes(s.phase)) {
    errors.push(`unknown phase ${s.phase}`);
  }

  const cards = new Array(CARD_TYPES).fill(0);
  for (const p of s.players ?? []) {
    if (!Number.isInteger(p.trains) || p.trains < 0 || p.trains > START_TRAINS) {
      errors.push(`${p.name}: trains must be 0–${START_TRAINS}`);
    }
    if (!Array.isArray(p.hand) || p.hand.length !== CARD_TYPES) {
      errors.push(`${p.name}: hand must have ${CARD_TYPES} slots`);
    } else {
      for (let c = 0; c < CARD_TYPES; c++) {
        const v = p.hand[c];
        if (!Number.isInteger(v) || v < 0) errors.push(`${p.name}: bad hand count`);
        else cards[c] += v;
      }
    }
    if (!Array.isArray(p.tickets)) errors.push(`${p.name}: tickets must be an array`);
  }

  for (const [zone, arr] of [["deck", s.deck], ["discard", s.discard], ["faceUp", s.faceUp]]) {
    if (!Array.isArray(arr)) { errors.push(`${zone} must be an array`); continue; }
    for (const c of arr) {
      if (!Number.isInteger(c) || c < 0 || c >= CARD_TYPES) errors.push(`invalid card in ${zone}`);
      else cards[c]++;
    }
  }
  if ((s.faceUp?.length ?? 0) > 5) errors.push("face-up row cannot hold more than 5 cards");

  for (let c = 0; c < CARD_TYPES; c++) {
    if (cards[c] > FULL_CARDS[c]) {
      errors.push(`too many ${c === LOCO ? "locomotives" : COLORS[c]} cards (${cards[c]}/${FULL_CARDS[c]})`);
    }
  }
  const totalCards = cards.reduce((a, b) => a + b, 0);
  if (totalCards !== 110) errors.push(`train cards must total 110 (found ${totalCards})`);

  if (s.claimed?.length !== ROUTES.length) errors.push("claimed must have one entry per route");
  for (const owner of s.claimed ?? []) {
    if (!Number.isInteger(owner) || owner < -1 || owner >= n) errors.push("claim owner is out of range");
  }

  let ticketTotal = 0;
  for (const p of s.players ?? []) ticketTotal += p.tickets?.length ?? 0;
  ticketTotal += s.ticketDeck?.length ?? 0;
  ticketTotal += s.pendingTickets?.length ?? 0;
  for (const h of s.draftHands ?? []) ticketTotal += h.length;
  const expected = VARIANTS[s.variant]?.tickets.length;
  if (expected && ticketTotal > expected) {
    errors.push(`too many destination tickets (${ticketTotal}/${expected})`);
  }

  return errors;
}

/* ------------------------------------------------------------------ */
/* Scenario -> concrete state                                          */
/* ------------------------------------------------------------------ */

export function scenarioFromState(state, viewer = 0, { reveal = false } = {}) {
  const players = state.players.map((p, i) => ({
    name: p.name,
    trains: p.trains,
    score: p.score,
    hand: reveal || i === viewer
      ? cardCountObject(p.hand)
      : { count: p.hand.reduce((a, b) => a + b, 0) },
    tickets: reveal || i === viewer
      ? p.tickets.map(formatTicket)
      : { count: p.tickets.length },
  }));

  const claimed = [];
  state.claimed.forEach((owner, i) => {
    if (owner >= 0) claimed.push({ ...formatRoute(i), owner });
  });

  let pendingTickets;
  if (state.pendingTickets) {
    pendingTickets = reveal || state.current === viewer
      ? state.pendingTickets.map(formatTicket)
      : { count: state.pendingTickets.length };
  }

  return {
    variant: state.variant,
    viewer,
    current: state.current,
    phase: state.phase,
    turn: state.turn,
    drawn: state.drawn,
    endTriggered: state.endTriggered,
    remainingTurns: state.remainingTurns,
    players,
    claimed,
    faceUp: state.faceUp.map(cardName),
    deck: reveal ? state.deck.map(cardName) : { count: state.deck.length },
    discard: reveal ? state.discard.map(cardName) : { count: state.discard.length },
    ticketDeck: reveal ? state.ticketDeck.map(formatTicket) : { count: state.ticketDeck.length },
    pendingTickets,
  };
}

export function stateFromScenario(input, rng = Math.random) {
  const sc = typeof input === "string" ? JSON.parse(input) : input;
  if (!sc || !VARIANTS[sc.variant]) throw new Error(`unknown variant "${sc?.variant}"`);
  const variant = VARIANTS[sc.variant];
  const playersSpec = sc.players;
  if (!Array.isArray(playersSpec) || playersSpec.length < 2 || playersSpec.length > 5) {
    throw new Error("players must be an array of 2–5 entries");
  }
  const n = playersSpec.length;
  const viewer = Number.isInteger(sc.viewer) ? sc.viewer : 0;
  if (viewer < 0 || viewer >= n) throw new Error("viewer is out of range");
  const phase = sc.phase ?? "main";
  if (phase === "draft") {
    throw new Error("scenarios cannot start in the opening draft — start in main, drawing or tickets");
  }

  /* ---- cards ---- */
  const hands = playersSpec.map((p) => parseHandSpec(p.hand));
  const faceUp = (sc.faceUp ?? []).map(resolveCardId);
  if (faceUp.length > 5) throw new Error("faceUp cannot hold more than 5 cards");
  let discardSpec = parseZoneSpec(sc.discard, "discard");
  if (!discardSpec) discardSpec = { cards: [], unknown: 0 };
  const deckSpec = parseZoneSpec(sc.deck, "deck");

  const used = new Array(CARD_TYPES).fill(0);
  for (const h of hands) for (let c = 0; c < CARD_TYPES; c++) used[c] += h.known[c];
  for (const c of faceUp) used[c]++;
  for (const c of discardSpec.cards) used[c]++;
  if (deckSpec) for (const c of deckSpec.cards) used[c]++;

  for (let c = 0; c < CARD_TYPES; c++) {
    if (used[c] > FULL_CARDS[c]) {
      throw new Error(`too many ${c === LOCO ? "locomotives" : COLORS[c]} cards (${used[c]}/${FULL_CARDS[c]})`);
    }
  }

  const hiddenHands = hands.reduce((a, h) => a + h.unknown, 0);
  const unassigned = FULL_CARDS.reduce((a, m, c) => a + (m - used[c]), 0);
  let deckUnknown;
  if (deckSpec) {
    deckUnknown = deckSpec.unknown;
  } else {
    deckUnknown = unassigned - hiddenHands - discardSpec.unknown;
    if (deckUnknown < 0) throw new Error(`hidden card counts exceed the ${unassigned} undeclared cards`);
  }
  const declaredUnknown = hiddenHands + discardSpec.unknown + deckUnknown;
  if (declaredUnknown !== unassigned) {
    throw new Error(
      `cards don't add up: ${unassigned} card(s) are not named, but ${declaredUnknown} are declared as unknown`,
    );
  }

  const cardPool = [];
  for (let c = 0; c < CARD_TYPES; c++) {
    for (let k = 0; k < FULL_CARDS[c] - used[c]; k++) cardPool.push(c);
  }
  shuffleWith(cardPool, rng);

  const deckCards = deckSpec ? deckSpec.cards.slice() : [];
  const deckHidden = take(cardPool, deckUnknown);
  deckCards.push(...deckHidden);
  if (deckHidden.length) shuffleWith(deckCards, rng);

  const discardCards = discardSpec.cards.slice();
  discardCards.push(...take(cardPool, discardSpec.unknown));

  const dealHand = (i) => {
    const hand = hands[i].known.slice();
    for (let k = 0; k < hands[i].unknown; k++) hand[take(cardPool, 1)[0]]++;
    return hand;
  };

  /* ---- tickets ---- */
  for (const p of playersSpec) {
    if (!p || typeof p !== "object") throw new Error("each player must be an object");
  }
  const playerTicketSpecs = playersSpec.map((p) => parseTicketSpec(p.tickets, variant));
  const deckTicketSpec = parseTicketSpec(sc.ticketDeck, variant);
  const pendingSpec = sc.pendingTickets != null ? parseTicketSpec(sc.pendingTickets, variant) : null;

  const knownTickets = [
    ...playerTicketSpecs.flatMap((s) => s.known),
    ...deckTicketSpec.known,
    ...(pendingSpec?.known ?? []),
  ];
  const ticketPool = variant.tickets.map((t) => ({ ...t }));
  for (const known of knownTickets) {
    const idx = ticketPool.findIndex((t) => (t.a === known.a && t.b === known.b) || (t.a === known.b && t.b === known.a));
    if (idx < 0) throw new Error(`ticket ${CITIES[known.a].name}–${CITIES[known.b].name} is no longer available`);
    ticketPool.splice(idx, 1);
  }
  shuffleWith(ticketPool, rng);

  const playerTicketUnknowns = playerTicketSpecs.map((s) => s.unknown);
  const pendingUnknown = pendingSpec?.unknown ?? 0;
  const otherUnknown = pendingUnknown + playerTicketUnknowns.reduce((a, b) => a + b, 0);
  let deckTicketUnknown = deckTicketSpec.unknown;
  if (sc.ticketDeck == null) {
    // Everything not assigned to a hand or the pending draw sits in the deck.
    deckTicketUnknown = ticketPool.length - otherUnknown;
    if (deckTicketUnknown < 0) throw new Error("hidden ticket counts exceed the deck");
  }
  if (deckTicketUnknown + otherUnknown !== ticketPool.length) {
    throw new Error(
      `destination tickets don't add up: ${ticketPool.length} unnamed, ${deckTicketUnknown + otherUnknown} declared unknown`,
    );
  }

  const players = playersSpec.map((p, i) => {
    const tickets = playerTicketSpecs[i].known.map((t) => ({ ...t }));
    for (let k = 0; k < playerTicketUnknowns[i]; k++) {
      const t = ticketPool.pop();
      if (!t) throw new Error("not enough destination tickets left to fill hidden hands");
      tickets.push(t);
    }
    return {
      index: i,
      name: p.name ?? (i === viewer ? "You" : `Player ${i + 1}`),
      isAI: p.isAI ?? i !== viewer,
      color: PLAYER_HEX[i],
      trains: p.trains ?? START_TRAINS,
      score: p.score ?? 0,
      hand: dealHand(i),
      tickets,
    };
  });

  const ticketDeck = deckTicketSpec.known.map((t) => ({ ...t }));
  for (let k = 0; k < deckTicketUnknown; k++) {
    const t = ticketPool.pop();
    if (!t) throw new Error("not enough destination tickets left for the deck");
    ticketDeck.push(t);
  }
  if (deckTicketUnknown) shuffleWith(ticketDeck, rng);

  let pendingTickets = null;
  if (pendingSpec) {
    pendingTickets = pendingSpec.known.map((t) => ({ ...t }));
    for (let k = 0; k < pendingUnknown; k++) {
      const t = ticketPool.pop();
      if (!t) throw new Error("not enough destination tickets left for the pending draw");
      pendingTickets.push(t);
    }
  } else if (phase === "tickets") {
    throw new Error("phase tickets needs pendingTickets");
  }
  if (phase === "tickets" && (!pendingTickets || pendingTickets.length === 0)) {
    throw new Error("phase tickets needs at least one pending ticket");
  }
  if (pendingSpec && phase !== "tickets") {
    throw new Error("pendingTickets is only valid in phase tickets");
  }

  /* ---- board ---- */
  const claimed = new Array(ROUTES.length).fill(-1);
  for (const entry of sc.claimed ?? []) {
    const idx = resolveRouteRef(entry);
    const owner = entry.owner ?? entry.player;
    if (!Number.isInteger(owner) || owner < 0 || owner >= n) throw new Error("route owner is out of range");
    if (claimed[idx] !== -1) throw new Error(`route ${idx} is claimed twice`);
    claimed[idx] = owner;
  }

  const current = Number.isInteger(sc.current) ? sc.current : 0;
  const seed = (Number.isInteger(sc.seed) ? sc.seed : Math.floor(rng() * 0xffffffff)) >>> 0;
  const s = {
    version: 1,
    seed,
    rngState: seed,
    numPlayers: n,
    variant: sc.variant,
    rules: variant,
    players,
    current,
    phase,
    draftIdx: 0,
    deck: deckCards,
    discard: discardCards,
    faceUp,
    ticketDeck,
    claimed,
    draftHands: [],
    pendingTickets,
    drawn: Number.isInteger(sc.drawn) ? sc.drawn : 0,
    turn: Number.isInteger(sc.turn) ? sc.turn : 0,
    endTriggered: !!sc.endTriggered,
    remainingTurns: Number.isInteger(sc.remainingTurns) ? sc.remainingTurns : 0,
    log: [{ kind: "start", msg: "Position set from scenario.", player: current, turn: 0 }],
    results: null,
  };

  const errors = validateState(s);
  if (errors.length) throw new Error(errors.join("\n"));
  return s;
}

/* ------------------------------------------------------------------ */
/* Information sets and determinization                                */
/* ------------------------------------------------------------------ */

export function informationState(state, viewer = 0) {
  const me = state.players[viewer];
  const publicPlayers = state.players.map((p, i) => ({
    player: i,
    name: p.name,
    trains: p.trains,
    score: p.score,
    handCount: p.hand.reduce((a, b) => a + b, 0),
    ticketCount: p.tickets.length,
    isViewer: i === viewer,
  }));
  const opponentHandTotal = state.players.reduce(
    (a, p, i) => a + (i === viewer ? 0 : p.hand.reduce((x, y) => x + y, 0)), 0,
  );
  const hiddenCards = state.deck.length + state.discard.length + opponentHandTotal;
  const hiddenTickets = state.ticketDeck.length
    + state.players.reduce((a, p, i) => a + (i === viewer ? 0 : p.tickets.length), 0)
    + (state.pendingTickets && state.current !== viewer ? state.pendingTickets.length : 0);

  return {
    variant: state.variant,
    viewer,
    current: state.current,
    phase: state.phase,
    turn: state.turn,
    endTriggered: state.endTriggered,
    remainingTurns: state.remainingTurns,
    public: {
      players: publicPlayers,
      claimed: state.claimed.slice(),
      faceUp: state.faceUp.slice(),
      deckCount: state.deck.length,
      discardCount: state.discard.length,
      ticketDeckCount: state.ticketDeck.length,
    },
    private: {
      hand: me.hand.slice(),
      tickets: me.tickets.map((t) => ({ ...t })),
      pendingTickets: state.current === viewer ? state.pendingTickets : null,
    },
    unknown: {
      cardTotal: hiddenCards,
      opponentHandTotal,
      ticketTotal: hiddenTickets,
    },
  };
}

/** Resample hidden cards and tickets, keeping the viewer's knowledge fixed. */
export function determinize(state, viewer = 0, rng = Math.random) {
  const s = cloneState(state);
  const n = s.numPlayers;

  const cardPool = [...s.deck, ...s.discard];
  const handSizes = s.players.map((p) => p.hand.reduce((a, b) => a + b, 0));
  for (let i = 0; i < n; i++) {
    if (i === viewer) continue;
    for (let c = 0; c < CARD_TYPES; c++) {
      for (let k = 0; k < s.players[i].hand[c]; k++) cardPool.push(c);
      s.players[i].hand[c] = 0;
    }
  }
  shuffleWith(cardPool, rng);

  const deckSize = s.deck.length;
  const discardSize = s.discard.length;
  s.deck = cardPool.splice(0, deckSize);
  s.discard = cardPool.splice(0, discardSize);
  for (let i = 0; i < n; i++) {
    if (i === viewer) continue;
    for (let k = 0; k < handSizes[i]; k++) s.players[i].hand[cardPool.pop()]++;
  }

  const ticketPool = s.ticketDeck.map((t) => ({ ...t }));
  const ticketSizes = s.players.map((p) => p.tickets.length);
  for (let i = 0; i < n; i++) {
    if (i === viewer) continue;
    ticketPool.push(...s.players[i].tickets);
    s.players[i].tickets = [];
  }
  let pendingSize = 0;
  if (s.phase === "tickets" && s.current !== viewer && s.pendingTickets) {
    pendingSize = s.pendingTickets.length;
    ticketPool.push(...s.pendingTickets);
    s.pendingTickets = null;
  }
  shuffleWith(ticketPool, rng);

  const ticketDeckSize = s.ticketDeck.length;
  s.ticketDeck = ticketPool.splice(0, ticketDeckSize);
  for (let i = 0; i < n; i++) {
    if (i === viewer) continue;
    for (let k = 0; k < ticketSizes[i]; k++) s.players[i].tickets.push(ticketPool.pop());
  }
  if (pendingSize) s.pendingTickets = ticketPool.splice(0, pendingSize);
  return s;
}
