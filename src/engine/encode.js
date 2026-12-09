// Fixed-size observation + action-mask encoding for reinforcement learning.
//
// `encodeObservation(state, playerIdx)` only reads information that player is
// allowed to know (own hand + tickets, public board, public counts). Opponent
// hands and deck order are *not* leaked, so the same encoder is valid for
// self-play with imperfect information.

import { CITIES, ROUTES } from "./map.js";
import {
  COLORS, LOCO, CARD_TYPES, START_TRAINS, TICKET_SLOTS,
  MAX_PENDING_TICKETS, MAX_PLAYERS,
} from "./constants.js";
import { actionMask } from "./game.js";
import { VARIANT_ORDER } from "./tickets.js";

const N_CITIES = CITIES.length;
const N_ROUTES = ROUTES.length;
const MAX_CARDS = 110;

export const OBS_SIZE =
  5 +                                  // current player one-hot
  MAX_PLAYERS * 4 +                    // public per-player stats
  5 +                                  // phase one-hot
  4 +                                  // variant one-hot
  4 +                                  // player count one-hot (2..5)
  7 +                                  // scalar globals
  CARD_TYPES +                         // own hand counts
  TICKET_SLOTS * (2 + N_CITIES) +      // own destination tickets
  N_ROUTES * (6 + 9 + 1) +             // board: owner, colour, length
  5 * CARD_TYPES +                     // face-up row
  MAX_PENDING_TICKETS * (2 + N_CITIES); // tickets being chosen

class Buf {
  constructor(size) { this.a = new Float32Array(size); this.i = 0; }
  val(x) { this.a[this.i++] = x; }
  one(k, n = 1) { if (k >= 0) this.a[this.i + k] = 1; this.i += n; }
  zeros(n) { this.i += n; }
}

function ticketBlock(b, tickets) {
  for (let i = 0; i < TICKET_SLOTS; i++) {
    const t = tickets[i];
    if (!t) { b.zeros(2 + N_CITIES); continue; }
    b.val(1);
    b.val(t.points / 25);
    b.one(t.a, N_CITIES);
    // Second city folded into the same multi-hot vector.
    b.a[b.i - N_CITIES + t.b] = 1;
  }
}

/**
 * @param {object} s engine state
 * @param {number} playerIdx perspective
 * @param {Float32Array} [out] optional reusable buffer of length OBS_SIZE
 */
export function encodeObservation(s, playerIdx, out) {
  const b = new Buf(OBS_SIZE);
  if (out && out.length === OBS_SIZE) { b.a = out; out.fill(0); }

  const me = s.players[playerIdx];

  // --- whose turn ---
  // One-hot over seats. A separate "is my turn" flag is unnecessary: the
  // viewer knows its own seat index.
  b.one(s.current, 5);

  // --- public player stats ---
  for (let p = 0; p < MAX_PLAYERS; p++) {
    const pl = s.players[p];
    if (!pl) { b.zeros(4); continue; }
    b.val(pl.trains / START_TRAINS);
    b.val(pl.score / 120);
    b.val(pl.hand.reduce((x, y) => x + y, 0) / 40);
    b.val(pl.tickets.length / TICKET_SLOTS);
  }

  // --- phase one-hot ---
  const phases = ["draft", "main", "drawing", "tickets", "gameover"];
  b.one(phases.indexOf(s.phase), phases.length);

  // --- variant (USA / 1910 / Big Cities / Mega) ---
  b.one(VARIANT_ORDER.indexOf(s.variant ?? "usa"), 4);

  // --- player count (2..5) ---
  b.one(s.numPlayers - 2, 4);

  // --- scalar globals ---
  b.val(s.drawn / 2);
  b.val(s.deck.length / MAX_CARDS);
  b.val(s.discard.length / MAX_CARDS);
  b.val(s.faceUp.filter((c) => c === LOCO).length / 5);
  b.val(s.endTriggered ? 1 : 0);
  b.val(Math.min(s.turn, 300) / 300);
  b.val(s.ticketDeck.length / 30);

  // --- own hand ---
  for (let c = 0; c < CARD_TYPES; c++) b.val(me.hand[c] / 12);

  // --- own tickets ---
  ticketBlock(b, me.tickets);

  // --- board ---
  for (let i = 0; i < N_ROUTES; i++) {
    const owner = s.claimed[i];
    b.one(owner === -1 ? 0 : owner + 1, 6);
    const colIdx = ROUTES[i].color === "gray" ? 8 : COLORS.indexOf(ROUTES[i].color);
    b.one(colIdx, 9);
    b.val(ROUTES[i].len / 6);
  }

  // --- face-up row ---
  for (let i = 0; i < 5; i++) {
    const c = s.faceUp[i];
    b.one(c === undefined ? -1 : c, CARD_TYPES);
  }

  // --- pending destination tickets ---
  const pending = s.pendingTickets ?? [];
  for (let i = 0; i < MAX_PENDING_TICKETS; i++) {
    const t = pending[i];
    if (!t) { b.zeros(2 + N_CITIES); continue; }
    b.val(1);
    b.val(t.points / 25);
    b.one(t.a, N_CITIES);
    b.a[b.i - N_CITIES + t.b] = 1;
  }

  return b.a;
}

/** Boolean mask over the fixed action space. */
export function encodeActionMask(s) {
  return actionMask(s);
}
