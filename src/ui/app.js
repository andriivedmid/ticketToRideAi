// Browser controller: renders the engine state and lets you play against the AI.

import {
  ACTION_COUNT, A_CLAIM, A_DECK, A_FACEUP, A_TICKETS, actionMask,
  applyAction, createGame, indexToAction, legalActions, paymentFor, routeLabel,
  ticketStatus,
} from "../engine/game.js";
import { CITIES, ROUTES } from "../engine/map.js";
import { COLORS, LOCO } from "../engine/constants.js";
import { VARIANTS, VARIANT_ORDER } from "../engine/tickets.js";
import { OBS_SIZE } from "../engine/encode.js";
import { informationState, scenarioFromState, stateFromJSON, stateFromScenario, stateToJSON } from "../engine/scenario.js";
import { boardSvg } from "./board.js";
import { heuristicAction } from "../ai/heuristic.js";
import { mctsAction } from "../ai/mcts.js";
import { createNeuralMcts } from "../ai/hard.js";
import { clearDefaultModel, loadDefaultModel, saveDefaultModel } from "../train/model-store.js";

const AI_NAMES = ["Ada", "Bessemer", "Casey"];

const CARD_HEX = {
  red: "#c0504d",
  orange: "#d97f2e",
  yellow: "#d9b13b",
  green: "#4f8a4a",
  blue: "#3f6ea6",
  purple: "#8c5a9e",
  black: "#3b3a38",
  white: "#f1ebde",
};

const ABBR = { red: "R", orange: "O", yellow: "Y", green: "G", blue: "B", purple: "P", black: "K", white: "W" };

const el = (id) => document.getElementById(id);
const board = el("board");
const hint = el("hint");
const overlay = el("overlay");
const overlayCard = el("overlayCard");

let state = null;
let humanIdx = 0;
let settings = { opponents: 1, skill: "normal", variant: "usa" };
let autoplay = false;
let aiGeneration = 0;
let busy = false;
let overlayMode = null;
let pickKey = null;
let pickSel = new Set();
let hintTimer = 0;
let editorFormat = "scenario";
let editorReveal = false;
let neuralPolicy = null;
let neuralInfo = null;
let modelReady = null;
let lastModelCheck = 0;

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

const actorIndex = () => (state.phase === "draft" ? state.draftIdx : state.current);
const isHumanTurn = () => state && !autoplay && state.phase !== "gameover" && actorIndex() === humanIdx;
const cardHex = (type) => (type === LOCO ? "#2b2f3a" : CARD_HEX[COLORS[type]]);
const cardLabel = (type) => (type === LOCO ? "Locomotive (wild)" : COLORS[type][0].toUpperCase() + COLORS[type].slice(1));

function toast(msg) {
  hint.textContent = msg;
  hint.classList.add("show");
  clearTimeout(hintTimer);
  hintTimer = setTimeout(() => hint.classList.remove("show"), 2400);
}

function setOverlay(html) {
  overlayCard.innerHTML = html;
  overlay.classList.remove("hidden");
}

function hideOverlay() {
  overlayMode = null;
  overlay.classList.add("hidden");
}

/* ------------------------------------------------------------------ */
/* Hard AI model                                                       */
/* ------------------------------------------------------------------ */

function updateAIHint() {
  const hint = document.getElementById("aiHint");
  const sub = document.getElementById("hardSkillSub");
  if (sub) sub.textContent = neuralPolicy ? "neural" : "MCTS";
  if (!hint) return;

  if (!neuralPolicy) {
    hint.textContent = "Hard AI uses MCTS with the heuristic evaluator — no default model loaded.";
    return;
  }
  const meta = neuralInfo?.meta ?? {};
  const bits = [`Hard AI uses the ${neuralInfo?.source === "bundled" ? "bundled" : "default"} model`];
  if (neuralInfo?.hidden) bits.push(`${neuralInfo.hidden} hidden`);
  const generations = meta.generations ?? meta.generation;
  if (generations) bits.push(`gen ${generations}`);
  if (typeof meta.winRate === "number") bits.push(`${Math.round(meta.winRate * 100)}% vs heuristic`);
  hint.textContent = `${bits.join(" · ")}.`;
}

function applyNeuralModel(model, meta = {}, source = "default") {
  const policy = createNeuralMcts(model, { iterations: 48, maxRollout: 24 });
  neuralPolicy = policy;
  neuralInfo = { meta, source, hidden: model.hidden };
  updateAIHint();
  return policy;
}

function clearNeuralModel() {
  neuralPolicy = null;
  neuralInfo = null;
  updateAIHint();
}

async function refreshNeuralModel({ keepCurrent = true } = {}) {
  try {
    const saved = await loadDefaultModel();
    if (saved?.model) {
      try {
        applyNeuralModel(saved.model, saved.meta ?? {}, saved.storage);
        return true;
      } catch (err) {
        console.warn("Ignoring incompatible default model:", err.message);
      }
    }
  } catch (err) {
    console.warn("Could not read the default model:", err);
  }

  const bundled = globalThis.TTR_BUNDLED_DEFAULT_MODEL;
  if (bundled) {
    try {
      applyNeuralModel(bundled, { bundled: true }, "bundled");
      return true;
    } catch (err) {
      console.warn("Ignoring incompatible bundled model:", err.message);
    }
  }

  if (!keepCurrent) clearNeuralModel();
  return false;
}

function openTrainer() {
  const frame = el("trainFrame");
  if (!frame.getAttribute("src")) frame.setAttribute("src", "./train.html");
  el("trainOverlay").classList.remove("hidden");
}

function closeTrainer() {
  el("trainOverlay").classList.add("hidden");
}

function scheduleModelRefresh() {
  const now = Date.now();
  if (now - lastModelCheck < 2000) return;
  lastModelCheck = now;
  refreshNeuralModel().catch(() => {});
}

/* ------------------------------------------------------------------ */
/* Setup screen                                                        */
/* ------------------------------------------------------------------ */

function showSetup() {
  aiGeneration++;
  autoplay = false;
  busy = false;
  overlayMode = "setup";
  const opp = settings.opponents;
  const skill = settings.skill;
  setOverlay(`
    <div class="kicker">Ticket to Ride · USA</div>
    <h2>Build your rail empire</h2>
    <p>Claim routes, complete destination tickets, and score the longest continuous line.
       Pick the original deck or the 1910, Big Cities and Mega expansions. The map, cards
       and rules run on a deterministic engine with a fixed action space — the same engine
       powers the self-play training harness.</p>

    <button class="btn link" id="positionBtn" type="button">Set up a custom board / known information →</button>
    <button class="btn link" id="trainLink" type="button">Train a neural network on self-play →</button>

    <div class="field">
      <label>Ticket set</label>
      <div class="seg" data-group="variant">
        ${VARIANT_ORDER.map((v) => `<button type="button" data-value="${v}" class="${settings.variant === v ? "on" : ""}">${VARIANTS[v].name}<small>${VARIANTS[v].deal} tk</small></button>`).join("")}
      </div>
      <p class="variant-note" id="variantNote">${VARIANTS[settings.variant].tagline}</p>
    </div>

    <div class="field">
      <label>Opponents</label>
      <div class="seg" data-group="opponents">
        ${[1, 2, 3].map((n) => `<button type="button" data-value="${n}" class="${opp === n ? "on" : ""}">${n}<small>${n === 1 ? "rival" : "rivals"}</small></button>`).join("")}
      </div>
    </div>

    <div class="field">
      <label>Opponent skill</label>
      <div class="seg" data-group="skill">
        <button type="button" data-value="easy" class="${skill === "easy" ? "on" : ""}">Easy<small>noisy</small></button>
        <button type="button" data-value="normal" class="${skill === "normal" ? "on" : ""}">Normal<small>heuristic</small></button>
        <button type="button" data-value="hard" class="${skill === "hard" ? "on" : ""}">Hard<small id="hardSkillSub">MCTS</small></button>
      </div>
      <p class="fine" id="aiHint"></p>
      <button class="btn link" id="loadAiBtn" type="button">Load AI model file…</button>
      <input id="aiFile" type="file" accept=".json,application/json" hidden />
    </div>

    <div class="field">
      <label>Seed (optional, for reproducible games)</label>
      <div class="seed-row">
        <input id="seedInput" inputmode="numeric" placeholder="random" autocomplete="off" />
        <button class="btn" id="randomSeed" type="button">Random</button>
      </div>
    </div>

    <div class="setup-actions">
      <button class="btn gold" id="startBtn" type="button">Start game</button>
      <button class="btn" id="demoBtn" type="button">Watch AI vs AI</button>
    </div>
    <p class="fine">Observation vector: ${OBS_SIZE} floats · action space: ${ACTION_COUNT} · 100 routes · 30 tickets</p>
  `);

  overlayCard.querySelectorAll(".seg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const group = btn.parentElement.dataset.group;
      btn.parentElement.querySelectorAll("button").forEach((b) => b.classList.remove("on"));
      btn.classList.add("on");
      settings[group] = group === "opponents" ? Number(btn.dataset.value) : btn.dataset.value;
      if (group === "variant") el("variantNote").textContent = VARIANTS[settings.variant].tagline;
    });
  });

  el("randomSeed").addEventListener("click", () => {
    el("seedInput").value = String(Math.floor(Math.random() * 1e9));
  });
  el("startBtn").addEventListener("click", () => startGame(el("seedInput").value));
  el("demoBtn").addEventListener("click", () => startGame(el("seedInput").value, true));
  el("positionBtn").addEventListener("click", openStateEditor);
  el("trainLink").addEventListener("click", openTrainer);
  el("loadAiBtn").addEventListener("click", () => el("aiFile").click());
  el("aiFile").addEventListener("change", async () => {
    const input = el("aiFile");
    const file = input.files?.[0];
    if (!file) return;
    try {
      const model = JSON.parse(await file.text());
      const meta = {
        source: file.name,
        hidden: model.hidden,
        generations: model.generations ?? 0,
        savedAt: new Date().toISOString(),
      };
      applyNeuralModel(model, meta, "file");
      try { await saveDefaultModel(model, meta); } catch { /* session-only is fine */ }
      toast("AI model loaded — Hard mode will use it.");
    } catch (err) {
      toast(`Could not load model: ${err.message}`);
    } finally {
      input.value = "";
    }
  });
  updateAIHint();
  el("seedInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") startGame(el("seedInput").value);
  });
}

/* ------------------------------------------------------------------ */
/* Game lifecycle                                                      */
/* ------------------------------------------------------------------ */

function startGame(seedText, demo = false) {
  autoplay = demo;
  const seed = seedText && !Number.isNaN(Number(seedText))
    ? Math.abs(Math.floor(Number(seedText))) >>> 0
    : (Math.random() * 0xffffffff) >>> 0;
  const numPlayers = settings.opponents + 1;
  const names = ["You", ...AI_NAMES].slice(0, numPlayers);
  const isAI = names.map((_, i) => i !== humanIdx);
  state = createGame({ numPlayers, seed, names, isAI, variant: settings.variant });
  busy = false;
  aiGeneration++;
  overlayMode = null;
  hideOverlay();
  render();
  toast(autoplay
    ? `${state.rules.name} demo ${seed} — both seats are played by the AI.`
    : `${state.rules.name} ${seed} — keep at least ${state.rules.keepMin} of ${state.rules.deal} tickets.`);
  maybeAI();
}

/* ------------------------------------------------------------------ */
/* Rendering                                                           */
/* ------------------------------------------------------------------ */

function render() {
  if (!state) return;
  const humanTurn = isHumanTurn();
  const mask = humanTurn ? actionMask(state) : null;

  board.innerHTML = boardSvg(state, humanTurn && state.phase === "main" ? mask : null);
  renderScores();
  renderTurn();
  renderHand();
  renderFaceUp(mask);
  renderTickets();
  renderLog();
  syncOverlay();
}

function renderScores() {
  const actor = state.phase === "gameover" ? -1 : actorIndex();
  el("scoreStrip").innerHTML = state.players.map((p) => `
    <div class="pill ${p.index === actor ? "current" : ""}">
      <span class="dot" style="background:${p.color}"></span>
      <span class="pname">${p.name}</span>
      ${p.index === humanIdx ? '<span class="you">you</span>' : ""}
      <span class="pstat">${p.score} pts</span>
      <span class="pstat">${p.trains} cars</span>
      <span class="pstat">${p.tickets.length} tk</span>
    </div>`).join("");
}

function renderTurn() {
  const actor = state.phase === "gameover" ? humanIdx : actorIndex();
  const p = state.players[actor];
  let sub;
  if (state.phase === "gameover") sub = "Game over — final scoring is on the table.";
  else if (state.phase === "draft") sub = `Opening draft: keep at least ${state.rules.keepMin} of your ${state.rules.deal} destination tickets.`;
  else if (state.phase === "tickets") sub = "Choose at least one destination ticket to keep.";
  else if (state.phase === "drawing") sub = "Draw one more card. A face-up locomotive ends your turn immediately.";
  else sub = "Claim a glowing route, take train cards, or draw destination tickets.";

  const mine = actor === humanIdx && !autoplay;
  const label = autoplay ? `${p.name} (demo)` : mine ? "Your turn" : `${p.name}'s turn`;
  el("turnPanel").innerHTML = `
    <div class="turn-line">
      <span class="dot" style="background:${p.color}"></span>
      <b>${label}</b>
      ${busy ? '<span class="thinking"><i></i><i></i><i></i></span>' : ""}
    </div>
    <p class="turn-sub">${sub}</p>
    <div class="meta">
      <span><b>${state.rules.name}</b></span>
      <span>turn <b>${state.turn + 1}</b></span>
      <span>deck <b>${state.deck.length}</b></span>
      <span>obs <b>${OBS_SIZE}</b></span>
      <span>actions <b>${ACTION_COUNT}</b></span>
    </div>`;
}

function renderHand() {
  const p = state.players[humanIdx];
  const order = [LOCO, 0, 1, 2, 3, 4, 5, 6, 7];
  const total = p.hand.reduce((a, b) => a + b, 0);
  el("handCount").textContent = `${total} cards`;
  el("hand").innerHTML = order.map((type) => {
    const n = p.hand[type];
    const isLoco = type === LOCO;
    return `<div class="chip ${isLoco ? "loco" : ""} ${n === 0 ? "zero" : ""}"
        style="${isLoco ? "" : `background:${cardHex(type)};${type === 7 ? "color:#2a2418;" : ""}`}"
        title="${cardLabel(type)}">
        ${n}<span class="lbl">${isLoco ? "wild" : COLORS[type]}</span>
      </div>`;
  }).join("");
}

function renderFaceUp(mask) {
  el("deckCount").textContent = `${state.deck.length} left`;
  el("faceUp").innerHTML = state.faceUp.map((type, i) => {
    const playable = mask && mask[A_FACEUP + i];
    const isLoco = type === LOCO;
    return `<button class="cardBtn ${isLoco ? "loco" : ""} ${playable ? "playable" : ""}"
      data-slot="${i}" type="button" ${mask && !playable ? "disabled" : ""}
      style="background:${cardHex(type)};${type === 7 ? "color:#2a2418;" : ""}"
      title="${cardLabel(type)}">${isLoco ? "★" : ABBR[COLORS[type]]}</button>`;
  }).join("");

  const deckBtn = el("deckBtn");
  const canDraw = mask && mask[A_DECK];
  deckBtn.classList.toggle("playable", !!canDraw);
  deckBtn.textContent = state.deck.length > 0 ? "Draw blind"
    : state.discard.length > 0 ? "Shuffle discard" : "Deck empty";
}

function renderTickets() {
  const status = ticketStatus(state, humanIdx);
  el("tickets").innerHTML = status.length
    ? status.map((t) => `
      <div class="ticket ${t.completed ? "done" : ""}">
        <div class="troute"><b>${CITIES[t.a].name}</b> → <b>${CITIES[t.b].name}</b></div>
        <div class="tpts">${t.points}</div>
        ${t.completed ? '<div class="tick">✓</div>' : ""}
      </div>`).join("")
    : '<div class="pick-note">No tickets yet.</div>';

  const btn = el("ticketsBtn");
  const can = isHumanTurn() && state.phase === "main" && state.ticketDeck.length > 0;
  btn.disabled = !can;
}

function renderLog() {
  const entries = state.log.slice(-28).reverse();
  el("log").innerHTML = entries.map((e) => `<li class="${e.kind}">${e.msg}</li>`).join("");
}

/* ------------------------------------------------------------------ */
/* Overlays                                                            */
/* ------------------------------------------------------------------ */

function syncOverlay() {
  if (overlayMode === "editor") return;
  if (state.phase === "gameover") { showResults(); return; }
  if (!isHumanTurn()) { hideOverlay(); return; }
  if (state.phase === "draft" || state.phase === "tickets") {
    const key = `${state.phase}:${state.turn}:${state.draftIdx}:${(state.pendingTickets ?? []).map((t) => `${t.a}-${t.b}`).join("|")}`;
    if (overlayMode !== "tickets" || pickKey !== key) showTicketPicker(key);
  } else {
    hideOverlay();
  }
}

function showTicketPicker(key) {
  overlayMode = "tickets";
  pickKey = key;
  const pending = state.pendingTickets ?? [];
  const min = state.phase === "draft" ? state.rules.keepMin : state.rules.keepDrawMin;
  // Preselect the most valuable tickets up to the minimum.
  pickSel = new Set();
  [...pending.keys()]
    .sort((a, b) => pending[b].points - pending[a].points)
    .slice(0, min)
    .forEach((i) => pickSel.add(i));
  renderPicker();
  overlay.classList.remove("hidden");
}

function renderPicker() {
  const pending = state.pendingTickets ?? [];
  const min = state.phase === "draft" ? state.rules.keepMin : state.rules.keepDrawMin;
  const draft = state.phase === "draft";
  setOverlay(`
    <div class="kicker">${draft ? "Opening draft" : "New destination tickets"}</div>
    <h2>${draft ? "Choose your opening tickets" : "Keep what you can finish"}</h2>
    <p class="pick-note">Tap tickets to keep or discard. Keep at least ${min}. Unkept tickets go under the deck; completed tickets score their value, missed ones cost you the same.</p>
    <div class="pick-grid">
      ${pending.map((t, i) => `
        <button class="pick ${pickSel.has(i) ? "sel" : ""}" data-pick="${i}" type="button">
          <span class="pcheck">✓</span>
          <div class="pfrom">${CITIES[t.a].name}</div>
          <div class="parrow">↓ direct connection ↓</div>
          <div class="pto">${CITIES[t.b].name}</div>
          <div class="ppts">${t.points}<small>points</small></div>
        </button>`).join("")}
    </div>
    <div class="setup-actions">
      <button class="btn gold" id="pickConfirm" type="button" ${pickSel.size < min ? "disabled" : ""}>
        Keep ${pickSel.size} ticket${pickSel.size === 1 ? "" : "s"}
      </button>
    </div>
    <p class="fine">${state.players[actorIndex()].name} · ${state.players[actorIndex()].trains} trains remaining</p>
  `);

  overlayCard.querySelectorAll(".pick").forEach((btn) => {
    btn.addEventListener("click", () => {
      const i = Number(btn.dataset.pick);
      if (pickSel.has(i)) pickSel.delete(i); else pickSel.add(i);
      renderPicker();
    });
  });

  const confirm = el("pickConfirm");
  if (confirm) {
    confirm.addEventListener("click", () => {
      if (pickSel.size < min) return;
      let mask = 0;
      for (const i of pickSel) mask |= 1 << i;
      hideOverlay();
      state = applyAction(state, { type: "keep", mask });
      afterHumanAction();
    });
  }
}

function showResults() {
  if (overlayMode === "results") return;
  overlayMode = "results";
  const ranked = [...state.results].sort((a, b) => b.total - a.total);
  const winnerNames = state.winner.map((i) => state.players[i].name);
  const youWon = state.winner.includes(humanIdx);
  const headline = youWon
    ? (winnerNames.length > 1 ? "It's a shared victory" : "You win")
    : `${winnerNames.join(" & ")} ${winnerNames.length > 1 ? "win" : "wins"}`;

  setOverlay(`
    <div class="kicker">Final scoring</div>
    <h2>${headline}</h2>
    <p>Route points are already banked. Destination tickets pay out now — ${state.rules.longestBonus && state.rules.globetrotterBonus
      ? "the longest railway and the most completed tickets both earn a bonus."
      : state.rules.longestBonus
        ? "the longest continuous railway earns +10."
        : state.rules.globetrotterBonus
          ? "the player with the most completed tickets earns +15."
          : "this variant has no bonus cards."}</p>
    <table class="results">
      <thead><tr><th>Player</th><th>Routes</th><th>Tickets</th><th>Bonus</th><th>Total</th></tr></thead>
      <tbody>
        ${ranked.map((r) => {
          const p = state.players[r.player];
          const bonusTitle = [
            r.longestBonus ? `Longest route +${r.longestBonus}` : "",
            r.globetrotterBonus ? `Most tickets +${r.globetrotterBonus}` : "",
          ].filter(Boolean).join(" · ") || "No bonus in this variant";
          return `<tr class="${state.winner.includes(r.player) ? "win" : ""}">
            <td><span class="who"><span class="dot" style="background:${p.color}"></span>${p.name}${r.player === humanIdx ? " (you)" : ""}</span>
              <span class="tnote">${r.completedCount}/${r.ticketsTotal} tickets · longest ${r.longest} cars</span></td>
            <td>${r.routePoints}</td>
            <td>${r.ticketPoints > 0 ? "+" : ""}${r.ticketPoints}</td>
            <td title="${bonusTitle}">${r.bonus ? `+${r.bonus}` : "—"}</td>
            <td><b>${r.total}</b></td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>
    <div class="setup-actions">
      <button class="btn gold" id="againBtn" type="button">Play again</button>
      <button class="btn" id="setupBtn" type="button">Change setup</button>
    </div>
    <p class="fine">Seed ${state.seed} · ${state.rules.name} · ${state.turn} turns played</p>
  `);

  el("againBtn").addEventListener("click", () => startGame("", autoplay));
  el("setupBtn").addEventListener("click", showSetup);
}

/* ------------------------------------------------------------------ */
/* Position editor                                                     */
/* ------------------------------------------------------------------ */

function editableState() {
  if (state) {
    let s = state;
    while (s.phase === "draft") {
      s = applyAction(s, { type: "keep", mask: (1 << s.rules.keepMin) - 1 });
    }
    return s;
  }
  const numPlayers = settings.opponents + 1;
  const names = ["You", ...AI_NAMES].slice(0, numPlayers);
  let s = createGame({
    numPlayers,
    seed: 424242,
    names,
    isAI: names.map((_, i) => i !== humanIdx),
    variant: settings.variant,
  });
  while (s.phase === "draft") {
    s = applyAction(s, { type: "keep", mask: (1 << s.rules.keepMin) - 1 });
  }
  return s;
}

function editorText(snapshot) {
  const obj = editorFormat === "full"
    ? stateToJSON(snapshot)
    : scenarioFromState(snapshot, humanIdx, { reveal: editorReveal });
  return JSON.stringify(obj, null, 2);
}

function openStateEditor() {
  aiGeneration++;
  busy = false;
  overlayMode = "editor";
  editorFormat = "scenario";
  editorReveal = false;
  renderEditor();
}

function renderEditor() {
  const snapshot = editableState();
  const full = editorFormat === "full";
  const info = informationState(snapshot, humanIdx);
  const knownHand = snapshot.players[humanIdx].hand.reduce((a, b) => a + b, 0);
  setOverlay(`
    <div class="kicker">Position editor</div>
    <h2>Set the board and information</h2>
    <p>Everything you name is <b>known</b>. Opponent hands, deck contents and unnamed
       tickets are <b>unknown</b> and sampled from the remaining pool when you apply.
       Use the full-state view to author a position card-for-card.</p>

    <div class="meta" style="margin-top:0;border-top:0;padding-top:0">
      <span>seat <b>${snapshot.players[humanIdx].name}</b></span>
      <span>known hand <b>${knownHand}</b></span>
      <span>known tickets <b>${snapshot.players[humanIdx].tickets.length}</b></span>
      <span>unknown cards <b>${info.unknown.cardTotal}</b></span>
      <span>unknown tickets <b>${info.unknown.ticketTotal}</b></span>
    </div>

    <div class="seg" id="formatSeg">
      <button type="button" data-format="scenario" class="${full ? "" : "on"}">Scenario<small>known + unknown</small></button>
      <button type="button" data-format="full" class="${full ? "on" : ""}">Full state<small>exact cards</small></button>
    </div>

    <label class="check ${full ? "disabled" : ""}">
      <input type="checkbox" id="revealHidden" ${editorReveal ? "checked" : ""} ${full ? "disabled" : ""} />
      Reveal hidden information (author every card and ticket exactly)
    </label>

    <textarea id="stateJson" class="state-json" spellcheck="false" autocomplete="off"></textarea>
    <div id="stateError" class="state-error"></div>

    <div class="setup-actions">
      <button class="btn gold" id="applyState" type="button">Apply position</button>
      <button class="btn" id="reloadState" type="button">Reload</button>
      <button class="btn ghost" id="cancelState" type="button">Cancel</button>
    </div>
    <p class="fine">Scenario keys: players[].hand (counts or {count, known}), players[].tickets
      ({from, to, points} or {count}), claimed [{from, to, color, slot, owner}],
      faceUp, deck, discard, ticketDeck, pendingTickets.</p>
  `);

  const area = el("stateJson");
  area.value = editorText(snapshot);

  overlayCard.querySelectorAll("#formatSeg button").forEach((btn) => {
    btn.addEventListener("click", () => {
      editorFormat = btn.dataset.format;
      renderEditor();
    });
  });

  const reveal = el("revealHidden");
  if (reveal && !full) {
    reveal.addEventListener("change", () => {
      editorReveal = reveal.checked;
      area.value = editorText(editableState());
    });
  }

  el("reloadState").addEventListener("click", () => {
    area.value = editorText(editableState());
    el("stateError").textContent = "";
  });

  el("cancelState").addEventListener("click", () => {
    hideOverlay();
    if (state) render(); else showSetup();
  });

  el("applyState").addEventListener("click", () => {
    try {
      const parsed = JSON.parse(area.value);
      const next = editorFormat === "full"
        ? stateFromJSON(parsed)
        : stateFromScenario(parsed);
      state = next;
      autoplay = false;
      aiGeneration++;
      busy = false;
      hideOverlay();
      render();
      toast("Position loaded — play continues from here.");
      maybeAI();
    } catch (err) {
      el("stateError").textContent = err.message;
    }
  });
}

/* ------------------------------------------------------------------ */
/* Human moves                                                         */
/* ------------------------------------------------------------------ */

function claimBlockReason(i) {
  const p = state.players[humanIdx];
  const route = ROUTES[i];
  if (state.claimed[i] >= 0) return "That route is already claimed.";
  if (p.trains < route.len) return "You don't have enough trains left for that route.";
  const pay = paymentFor(state, humanIdx, i);
  if (!pay) {
    return `You need ${route.len} ${route.color === "gray" ? "matching" : route.color} card${route.len > 1 ? "s" : ""} (locomotives count as wild).`;
  }
  return "That route is blocked — the parallel track is already in use.";
}

function afterHumanAction() {
  aiGeneration++;
  busy = false;
  render();
  maybeAI();
}

function humanRoute(i) {
  if (!isHumanTurn()) return toast("Wait for your turn.");
  if (state.phase !== "main") return toast("Finish drawing your cards first.");
  const mask = actionMask(state);
  if (!mask[A_CLAIM + i]) return toast(claimBlockReason(i));
  state = applyAction(state, { type: "route", route: i });
  afterHumanAction();
}

function humanFaceUp(slot) {
  if (!isHumanTurn()) return toast("Wait for your turn.");
  if (state.phase !== "main" && state.phase !== "drawing") return toast("You can't draw cards right now.");
  const mask = actionMask(state);
  if (!mask[A_FACEUP + slot]) {
    return toast(state.faceUp[slot] === LOCO && state.drawn > 0
      ? "A face-up locomotive must be your first draw."
      : "Can't take that card.");
  }
  state = applyAction(state, { type: "faceUp", slot });
  afterHumanAction();
}

function humanDeck() {
  if (!isHumanTurn()) return toast("Wait for your turn.");
  if (state.phase !== "main" && state.phase !== "drawing") return toast("You can't draw cards right now.");
  const mask = actionMask(state);
  if (!mask[A_DECK]) return toast("The deck and discard pile are empty.");
  state = applyAction(state, { type: "deck" });
  afterHumanAction();
}

function humanTickets() {
  if (!isHumanTurn()) return toast("Wait for your turn.");
  if (state.phase !== "main") return toast("Finish your action first.");
  if (state.ticketDeck.length === 0) return toast("No destination tickets left.");
  state = applyAction(state, { type: "tickets" });
  afterHumanAction();
}

/* ------------------------------------------------------------------ */
/* AI turns                                                            */
/* ------------------------------------------------------------------ */

function maybeAI() {
  if (!state || state.phase === "gameover") return;
  if (isHumanTurn()) return;
  if (busy) return;

  const gen = aiGeneration;
  busy = true;
  renderTurn();

  const delay = autoplay ? 35 : 280 + Math.random() * 320;
  setTimeout(async () => {
    if (gen !== aiGeneration || !state || state.phase === "gameover") { busy = false; return; }
    let idx = null;
    try {
      if (settings.skill === "hard") {
        if (modelReady) {
          try { await modelReady; } catch { /* fall back to MCTS */ }
        }
        if (gen !== aiGeneration || !state || state.phase === "gameover") { busy = false; return; }
        if (neuralPolicy) {
          try {
            idx = neuralPolicy(state, Math.random);
          } catch (err) {
            console.warn("Neural hard AI failed, using MCTS:", err);
            idx = null;
          }
        }
        if (idx == null) idx = mctsAction(state, { iterations: 48, maxRollout: 26 });
      }
      if (idx === null) {
        idx = heuristicAction(state, Math.random, settings.skill === "easy"
          ? { epsilon: 0.35, noise: 1.8 }
          : { noise: 0.6 });
      }
    } catch (err) {
      console.error(err);
    }
    if (idx === null || !legalActions(state).length) { busy = false; return; }
    state = applyAction(state, indexToAction(idx));
    busy = false;
    render();
    maybeAI();
  }, delay);
}

/* ------------------------------------------------------------------ */
/* Wiring                                                              */
/* ------------------------------------------------------------------ */

board.addEventListener("click", (e) => {
  const g = e.target.closest?.("[data-route]");
  if (!g) return;
  humanRoute(Number(g.dataset.route));
});

board.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const g = e.target.closest?.("[data-route]");
  if (!g) return;
  e.preventDefault();
  humanRoute(Number(g.dataset.route));
});

el("faceUp").addEventListener("click", (e) => {
  const btn = e.target.closest?.("[data-slot]");
  if (btn) humanFaceUp(Number(btn.dataset.slot));
});

el("deckBtn").addEventListener("click", humanDeck);
el("ticketsBtn").addEventListener("click", humanTickets);

el("stateBtn").addEventListener("click", openStateEditor);
el("closeTrainBtn").addEventListener("click", closeTrainer);

el("newGameBtn").addEventListener("click", () => {
  aiGeneration++;
  busy = false;
  showSetup();
});

overlay.addEventListener("click", (e) => {
  // Clicking the backdrop does nothing: every overlay has explicit actions.
  if (e.target === overlay && overlayMode === "results") hideOverlay();
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && overlayMode === "results") hideOverlay();
});

window.addEventListener("message", (event) => {
  const data = event.data;
  if (data?.type === "ttr-default-model" && data.model) {
    try {
      applyNeuralModel(data.model, data.meta ?? {}, "training tab");
      saveDefaultModel(data.model, data.meta ?? {}).catch(() => {});
      toast("Hard AI updated — the new default model is now used by Hard mode.");
    } catch (err) {
      console.warn("Ignored model from training tab:", err.message);
    }
  } else if (data?.type === "ttr-default-cleared") {
    clearDefaultModel().catch(() => {});
    clearNeuralModel();
    refreshNeuralModel({ keepCurrent: false }).catch(() => {});
  }
});

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) scheduleModelRefresh();
});
window.addEventListener("focus", scheduleModelRefresh);

modelReady = refreshNeuralModel({ keepCurrent: false });

// Boot: allow ?seed=... for reproducible games from the URL.
const urlSeed = new URLSearchParams(location.search).get("seed");
if (urlSeed) {
  startGame(urlSeed);
} else {
  showSetup();
}
