// Shared, rules-level constants for the USA base game.

export const COLORS = [
  "red", "orange", "yellow", "green", "blue", "purple", "black", "white",
];

// Card ids 0..7 are the wagon colours above, 8 is a locomotive (wild).
export const LOCO = 8;
export const CARD_TYPES = 9;
export const GRAY = "gray";

export const COLOR_INDEX = Object.fromEntries(COLORS.map((c, i) => [c, i]));

export const START_TRAINS = 45;
export const TRAIN_CARDS_PER_COLOR = 12;
export const LOCOMOTIVES = 14;

export const START_HAND = 4;
export const MAX_PLAYERS = 5;

// Points for claiming a route of 1..6 cars (index = length).
export const ROUTE_POINTS = [0, 1, 2, 4, 7, 10, 15];

// Physical train colours for players (distinct from wagon colours).
export const PLAYER_COLORS = [
  "#e05561", "#2ea888", "#5b6ef5", "#e2a83c", "#8e6fb8",
];
export const PLAYER_NAMES = ["Red", "Green", "Blue", "Gold", "Purple"];

// How many tickets of a single hand are encoded into an observation.
export const TICKET_SLOTS = 20;
// Most destination tickets revealed while choosing (Mega deals 5).
export const MAX_PENDING_TICKETS = 5;
// Keep-subset actions: bitmasks 1..(2^5 - 1).
export const KEEP_ACTION_COUNT = 31;
