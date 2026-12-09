// SVG board renderer. Pure string output: the caller swaps innerHTML, which
// keeps the DOM small and makes each frame trivially cheap.

import { CITIES, ROUTES } from "../engine/map.js";
import { A_CLAIM } from "../engine/game.js";

const W = 1000;
const H = 720;
const PAD_X = 46;
const PAD_Y = 34;
const SPAN_X = 912;
const SPAN_Y = 648;

export function cityPos(i) {
  const c = CITIES[i];
  return { x: PAD_X + c.x * SPAN_X, y: PAD_Y + c.y * SPAN_Y };
}

const ROUTE_HEX = {
  red: "#c0504d", orange: "#d97f2e", yellow: "#d9b13b", green: "#4f8a4a",
  blue: "#3f6ea6", purple: "#8c5a9e", black: "#3b3a38", white: "#efe9dc",
  gray: "#9c9486",
};

function mix(hex, other, t) {
  const a = hex.replace("#", "");
  const b = other.replace("#", "");
  const pa = [0, 2, 4].map((i) => parseInt(a.slice(i, i + 2), 16));
  const pb = [0, 2, 4].map((i) => parseInt(b.slice(i, i + 2), 16));
  const out = pa.map((v, i) => Math.round(v + (pb[i] - v) * t));
  return `#${out.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

// Offsets for crowded city labels: [dx, dy, anchor]
const LABEL = {
  "Boston": [-11, -8, "end"],
  "New York": [10, 2, "start"],
  "Montreal": [-6, -10, "end"],
  "Washington": [10, 4, "start"],
  "Toronto": [9, 0, "start"],
  "Pittsburgh": [-9, 3, "end"],
  "Raleigh": [9, 4, "start"],
  "Charleston": [9, 6, "start"],
  "Atlanta": [-9, 10, "end"],
  "Chicago": [-7, -9, "end"],
  "Sault St. Marie": [2, -11, "middle"],
  "Duluth": [-8, -4, "end"],
  "Nashville": [5, 13, "start"],
  "Saint Louis": [-9, 2, "end"],
  "Kansas City": [-9, 2, "end"],
  "Omaha": [-9, -2, "end"],
  "Oklahoma City": [1, 15, "middle"],
  "Dallas": [-9, 2, "end"],
  "Houston": [9, 6, "start"],
  "New Orleans": [1, 16, "middle"],
  "Little Rock": [9, -2, "start"],
  "Helena": [0, -11, "middle"],
  "Salt Lake City": [1, 16, "middle"],
  "Denver": [9, 1, "start"],
  "Santa Fe": [6, 14, "start"],
  "Phoenix": [1, 15, "middle"],
  "El Paso": [1, 16, "middle"],
  "Los Angeles": [1, 16, "middle"],
  "Las Vegas": [0, -11, "middle"],
  "San Francisco": [-2, 16, "middle"],
  "Portland": [9, -3, "start"],
  "Seattle": [9, -4, "start"],
  "Vancouver": [9, -2, "start"],
  "Calgary": [9, -1, "start"],
  "Winnipeg": [9, -1, "start"],
  "Miami": [10, 10, "start"],
};

// Group parallel routes so double routes sit side by side.
const groups = new Map();
ROUTES.forEach((r, i) => {
  const key = `${Math.min(r.a, r.b)}-${Math.max(r.a, r.b)}`;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(i);
});

function routeGeometry(i) {
  const r = ROUTES[i];
  const group = groups.get(`${Math.min(r.a, r.b)}-${Math.max(r.a, r.b)}`);
  const slot = group.indexOf(i);
  const off = (slot - (group.length - 1) / 2) * 9.5;

  const A = cityPos(r.a);
  const B = cityPos(r.b);
  const dx = B.x - A.x;
  const dy = B.y - A.y;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;
  const nx = -uy;
  const ny = ux;
  const trim = 11;

  return {
    ax: A.x + ux * trim + nx * off,
    ay: A.y + uy * trim + ny * off,
    bx: B.x - ux * trim + nx * off,
    by: B.y - uy * trim + ny * off,
    angle: (Math.atan2(uy, ux) * 180) / Math.PI,
  };
}

function routeSvg(i, s, legal) {
  const r = ROUTES[i];
  const g = routeGeometry(i);
  const owner = s.claimed[i];
  const isLegal = legal && legal[A_CLAIM + i];
  const length = Math.hypot(g.bx - g.ax, g.by - g.ay);
  const seg = length / r.len;
  const carW = Math.min(Math.max(seg * 0.86, 4), 15);
  const carH = 7.2;

  const base = ROUTE_HEX[r.color] ?? "#9c9486";
  const fill = owner >= 0
    ? s.players[owner].color
    : isLegal ? base : mix(base, "#f4ecdc", 0.3);
  const stroke = owner >= 0
    ? "rgba(255,255,255,.65)"
    : r.color === "white" ? "#b9ae9b" : "rgba(60,50,35,.22)";

  let cars = "";
  for (let j = 0; j < r.len; j++) {
    const t = (j + 0.5) / r.len;
    const cx = g.ax + (g.bx - g.ax) * t;
    const cy = g.ay + (g.by - g.ay) * t;
    cars += `<rect x="${(-carW / 2).toFixed(2)}" y="${(-carH / 2).toFixed(2)}" width="${carW.toFixed(2)}" height="${carH}" rx="2.4" fill="${fill}" stroke="${stroke}" stroke-width="0.8" transform="translate(${cx.toFixed(2)},${cy.toFixed(2)}) rotate(${g.angle.toFixed(2)})"/>`;
  }

  const title = `${CITIES[r.a].name} – ${CITIES[r.b].name}\n${r.len} cars · ${r.color}${owner >= 0 ? `\nClaimed by ${s.players[owner].name}` : ""}`;

  return `<g class="route${isLegal ? " legal" : ""}${owner >= 0 ? " claimed" : ""}" data-route="${i}" tabindex="0" role="button" aria-label="${CITIES[r.a].name} to ${CITIES[r.b].name}">
    <title>${title}</title>
    ${isLegal ? `<line x1="${g.ax}" y1="${g.ay}" x2="${g.bx}" y2="${g.by}" stroke="#e9b64c" stroke-width="13" stroke-linecap="round" opacity="0.4"/>` : ""}
    <line x1="${g.ax}" y1="${g.ay}" x2="${g.bx}" y2="${g.by}" stroke="${stroke}" stroke-width="9" stroke-linecap="round" opacity="0.55"/>
    ${cars}
    <line class="hit" x1="${g.ax}" y1="${g.ay}" x2="${g.bx}" y2="${g.by}" stroke="transparent" stroke-width="13"/>
  </g>`;
}

function citySvg(i) {
  const c = CITIES[i];
  const { x, y } = cityPos(i);
  const [dx, dy, anchor] = LABEL[c.name] ?? [0, -10, "middle"];
  return `<g class="city">
    <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6.2" fill="#2f2a22" stroke="#f8f0df" stroke-width="2"/>
    <text x="${(x + dx).toFixed(1)}" y="${(y + dy).toFixed(1)}" text-anchor="${anchor}">${c.name}</text>
  </g>`;
}

export function boardSvg(s, legalMask) {
  const routes = ROUTES.map((_, i) => routeSvg(i, s, legalMask)).join("");
  const cities = CITIES.map((_, i) => citySvg(i)).join("");
  return `<defs>
      <pattern id="grid" width="26" height="26" patternUnits="userSpaceOnUse">
        <path d="M26 0H0V26" fill="none" stroke="#d9cdb8" stroke-width="0.5" opacity="0.35"/>
      </pattern>
    </defs>
    <rect width="${W}" height="${H}" fill="url(#grid)"/>
    <g class="routes">${routes}</g>
    <g class="cities">${cities}</g>`;
}

export const BOARD_SIZE = { width: W, height: H };
