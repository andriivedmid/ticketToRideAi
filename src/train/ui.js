// Controller for the standalone self-play training page.

import { VARIANTS, VARIANT_ORDER } from "../engine/tickets.js";
import { CITIES, ROUTES } from "../engine/map.js";
import { ACTION_COUNT } from "../engine/game.js";
import { OBS_SIZE } from "../engine/encode.js";
import { SelfPlayTrainer } from "./trainer.js";
import { ParallelTrainer } from "./parallel-trainer.js";
import { TinyNet } from "./mlp.js";
import { clearDefaultModel, loadDefaultModel, saveDefaultModel } from "./model-store.js";

const $ = (id) => document.getElementById(id);

const PRESETS = {
  quick: { gamesPerGen: 8, generations: 2, epochs: 2, hidden: 64, batch: 32, lr: 0.0015, evalGames: 8 },
  standard: { gamesPerGen: 24, generations: 5, epochs: 5, hidden: 96, batch: 32, lr: 0.0015, evalGames: 24 },
  deep: { gamesPerGen: 40, generations: 10, epochs: 8, hidden: 128, batch: 32, lr: 0.001, evalGames: 32 },
};

let trainer = null;
let running = false;
let history = [];
let lastModel = null;
let lastBest = null;
let lastConfig = null;
let lastGenerations = 0;
let startedAt = 0;
let timer = null;
let savedDefault = null;
let continuation = null;
let defaultReady = null;

function fmtTime(ms) {
  const total = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m > 0 ? `${m}m ${String(s).padStart(2, "0")}s` : `${s}s`;
}

function setPhase(text) {
  $("phase").textContent = text;
}

function logLine(text, isError = false) {
  const pre = $("log");
  const line = `${startedAt ? `[${fmtTime(Date.now() - startedAt)}] ` : ""}${text}\n`;
  if (isError) {
    const span = document.createElement("span");
    span.className = "err";
    span.textContent = line;
    pre.appendChild(span);
  } else {
    pre.appendChild(document.createTextNode(line));
  }
  if (pre.textContent.length > 40000) pre.textContent = pre.textContent.slice(-30000);
  pre.scrollTop = pre.scrollHeight;
}

function adoptDefaultHidden(hidden) {
  const select = $("cfgHidden");
  if (![...select.options].some((opt) => Number(opt.value) === hidden)) {
    select.add(new Option(String(hidden), String(hidden)));
  }
  select.value = String(hidden);
  select.disabled = true;
}

function bundledDefault() {
  const model = globalThis.TTR_BUNDLED_DEFAULT_MODEL;
  if (!model) return null;
  if (model.obsSize !== OBS_SIZE || model.actionCount !== ACTION_COUNT) return null;
  return model;
}

function updateDefaultNote() {
  const note = $("defaultNote");
  const forget = $("forgetDefault");
  const start = continuation ?? savedDefault;
  if (!start) {
    note.textContent = "Starting weights: random";
    forget.hidden = true;
    return;
  }
  const meta = start.meta ?? {};
  const kind = start.storage === "session"
    ? "last run"
    : start.storage === "bundled"
      ? "bundled default"
      : start.storage === "file"
        ? "loaded model"
        : "saved default";
  const bits = [kind, `${start.model.hidden} hidden`];
  const generations = meta.generations ?? meta.generation ?? start.model.generations;
  if (generations) bits.push(`gen ${generations}`);
  if (typeof meta.winRate === "number") bits.push(`${Math.round(meta.winRate * 100)}% vs heuristic`);
  if (meta.variant) bits.push(VARIANTS[meta.variant]?.name ?? meta.variant);
  note.textContent = `Starting weights: ${bits.join(" · ")}`;
  forget.hidden = false;
}

async function initDefault() {
  try {
    const saved = await loadDefaultModel();
    if (saved?.model) {
      if (saved.model.obsSize !== OBS_SIZE || saved.model.actionCount !== ACTION_COUNT) {
        logLine("Saved default uses an incompatible model format; ignoring it.", true);
      } else {
        savedDefault = saved;
        adoptDefaultHidden(saved.model.hidden);
        const meta = saved.meta ?? {};
        logLine(`Found saved default (${saved.storage}${meta.generation ? `, gen ${meta.generation}` : ""}). New runs start from it.`);
        updateDefaultNote();
        return;
      }
    }
  } catch (err) {
    logLine(`Could not read the saved default: ${err.message}`, true);
  }

  const bundled = bundledDefault();
  if (bundled) {
    savedDefault = { model: bundled, meta: { bundled: true }, storage: "bundled" };
    adoptDefaultHidden(bundled.hidden);
    logLine("Using the bundled default model from models/default.json.");
  }
  updateDefaultNote();
}

let gameWindow = null;

// The game pings this page after opening it. Storing event.source gives us a
// reliable return channel even when the browser strips window.opener.
window.addEventListener("message", (event) => {
  if (event.data?.type === "ttr-game-hello" && event.source) {
    gameWindow = event.source;
    try { event.source.postMessage({ type: "ttr-game-hello-ack" }, "*"); } catch { /* ignore */ }
  }
});

function notifyOpener(message) {
  const target = (window.parent && window.parent !== window)
    ? window.parent
    : (gameWindow ?? window.opener);
  try {
    if (target) target.postMessage(message, "*");
  } catch {
    // window may have closed; storage/bundled fallback remains
  }
}

async function makeDefault() {
  if (!lastModel) return;
  const totalGenerations = lastGenerations
    || lastModel?.generations
    || savedDefault?.meta?.generations
    || 0;
  const meta = {
    generation: lastBest?.generation ?? null,
    generations: totalGenerations,
    winRate: lastBest?.winRate ?? null,
    lossP: lastBest?.lossP ?? null,
    variant: lastConfig?.variant ?? null,
    hidden: lastModel.hidden,
    savedAt: new Date().toISOString(),
  };
  try {
    const storage = await saveDefaultModel(lastModel, meta);
    savedDefault = { model: lastModel, meta, storage };
    continuation = savedDefault;
    adoptDefaultHidden(lastModel.hidden);
    updateDefaultNote();
    notifyOpener({ type: "ttr-default-model", model: lastModel, meta });
    logLine(`Saved as the default model (${storage}). Future runs start from it.`);
    setPhase("Default model saved");
  } catch (err) {
    logLine(`Could not save the default: ${err.message}`, true);
    setPhase("Could not save default — see log");
  }
}

async function forgetDefault() {
  await clearDefaultModel();
  savedDefault = null;
  continuation = null;
  const bundled = bundledDefault();
  if (bundled) {
    savedDefault = { model: bundled, meta: { bundled: true }, storage: "bundled" };
    adoptDefaultHidden(bundled.hidden);
    logLine("Cleared the saved default; using the bundled default.");
  } else {
    $("cfgHidden").disabled = false;
    logLine("Cleared the saved default. New runs start from random weights.");
  }
  notifyOpener({ type: "ttr-default-cleared" });
  updateDefaultNote();
}

function setBar(id, fraction) {
  const bar = $(id);
  const pct = Math.max(0, Math.min(100, fraction * 100));
  bar.style.width = `${pct}%`;
}

function stat(id, text, cls) {
  const node = $(id);
  node.textContent = text;
  node.className = cls ?? "";
}

function initWorkerSelect() {
  const cores = Math.max(1, navigator.hardwareConcurrency || 4);
  const select = $("cfgWorkers");
  const values = [...new Set([1, 2, 4, Math.min(8, cores), cores])]
    .filter((n) => n >= 1 && n <= cores)
    .sort((a, b) => a - b);
  select.innerHTML = `<option value="auto">All cores (${cores})</option>`
    + values.map((n) => `<option value="${n}">${n}</option>`).join("");
  select.value = "auto";
}

function readConfig() {
  const num = (id, fallback) => {
    const v = Number($(id).value);
    return Number.isFinite(v) ? v : fallback;
  };
  const cores = Math.max(1, navigator.hardwareConcurrency || 4);
  const workerChoice = $("cfgWorkers").value;
  const workers = workerChoice === "auto"
    ? cores
    : Math.max(1, Math.min(32, Number(workerChoice) || 1));

  return {
    variant: $("cfgVariant").value,
    players: Number($("cfgPlayers").value),
    workers,
    gamesPerGen: Math.max(1, Math.round(num("cfgGames", 24))),
    generations: Math.max(1, Math.round(num("cfgGens", 5))),
    epochs: Math.max(1, Math.round(num("cfgEpochs", 5))),
    hidden: Number($("cfgHidden").value),
    batch: Number($("cfgBatch").value),
    lr: Math.max(1e-6, num("cfgLr", 0.0015)),
    epsilon: Math.max(0, Math.min(1, num("cfgEpsilon", 0.12))),
    evalGames: Math.max(2, Math.round(num("cfgEval", 16))),
    evalEpsilon: 0.1,
    behavior: $("cfgBehavior").value,
    seed: Math.max(0, Math.round(num("cfgSeed", 1234))) >>> 0,
  };
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  $("cfgGames").value = p.gamesPerGen;
  $("cfgGens").value = p.generations;
  $("cfgEpochs").value = p.epochs;
  $("cfgHidden").value = String(p.hidden);
  $("cfgBatch").value = String(p.batch);
  $("cfgLr").value = String(p.lr);
  $("cfgEval").value = String(p.evalGames);
}

function markCustom() {
  if ($("cfgPreset").value !== "custom") $("cfgPreset").value = "custom";
}

function setRunningUI(isRunning) {
  $("startBtn").disabled = isRunning;
  $("pauseBtn").disabled = !isRunning;
  $("stopBtn").disabled = !isRunning;
  $("downloadBtn").disabled = isRunning || !lastModel;
  $("defaultBtn").disabled = isRunning || !lastModel;
  $("pauseBtn").textContent = "Pause";
  document.querySelectorAll(".setup input, .setup select").forEach((node) => {
    if (node.id !== "cfgPreset") node.disabled = isRunning;
  });
  $("cfgPreset").disabled = isRunning;
  if (savedDefault || continuation) $("cfgHidden").disabled = true;
}

function updateStats({ gen, samples, lossP, lossV, accuracy, winRate }) {
  if (gen != null) stat("statGen", String(gen));
  if (samples != null) stat("statSamples", samples.toLocaleString());
  if (lossP != null) stat("statPLoss", lossP.toFixed(3));
  if (lossV != null) stat("statVLoss", lossV.toFixed(3));
  if (accuracy != null) stat("statAcc", `${(accuracy * 100).toFixed(0)}%`, accuracy > 0.5 ? "good" : "warn");
  if (winRate != null) stat("statWin", `${(winRate * 100).toFixed(0)}%`, winRate >= 0.5 ? "good" : "warn");
}

/* ------------------------------------------------------------------ */
/* Chart                                                               */
/* ------------------------------------------------------------------ */

function niceLossMax(value) {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const step = value <= 1 ? 0.25 : value <= 2 ? 0.5 : value <= 5 ? 1 : 2;
  return Math.ceil(value / step) * step;
}

function formatLoss(value) {
  if (value === 0) return "0";
  if (value >= 1) return value.toFixed(1).replace(/\.0$/, "");
  return value.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
}

function chartLabelStride(count, plotWidth) {
  if (count <= 1) return 1;
  const maxLabels = Math.max(2, Math.floor(plotWidth / 72));
  if (count <= maxLabels) return 1;
  const needed = Math.ceil(count / maxLabels);
  const nice = [5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000];
  return nice.find((step) => step >= needed) ?? needed;
}

function drawChart() {
  const canvas = $("chart");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const padL = 50;
  const padR = 54;
  const padT = 24;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const lossMax = niceLossMax(Math.max(1, ...history.map((h) => h.lossP)));

  ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(255,255,255,.07)";
  ctx.lineWidth = 1;
  ctx.font = "11px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.fillStyle = "rgba(152,161,178,.75)";
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();

    ctx.textAlign = "right";
    ctx.fillText(`${100 - i * 25}%`, padL - 8, y + 4);

    ctx.textAlign = "left";
    ctx.fillText(formatLoss((lossMax * (4 - i)) / 4), padL + plotW + 8, y + 4);
  }

  ctx.textAlign = "right";
  ctx.fillStyle = "rgba(152,161,178,.55)";
  ctx.fillText("win %", padL, 13);
  ctx.textAlign = "left";
  ctx.fillText("loss", padL + plotW + 8, 13);

  if (!history.length) {
    ctx.fillStyle = "rgba(152,161,178,.7)";
    ctx.textAlign = "center";
    ctx.fillText("Start training to see the learning curves.", padL + plotW / 2, padT + plotH / 2);
    return;
  }

  const n = history.length;
  const xFor = (i) => (n === 1 ? padL + plotW / 2 : padL + (plotW * i) / (n - 1));
  const yWin = (v) => padT + plotH * (1 - Math.max(0, Math.min(1, v)));
  const yLoss = (v) => padT + plotH * (1 - Math.max(0, Math.min(1, v / lossMax)));

  // policy loss
  ctx.strokeStyle = "#e7b44c";
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((h, i) => {
    const px = xFor(i);
    const py = yLoss(h.lossP);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // win rate
  ctx.strokeStyle = "#4ecb8f";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  history.forEach((h, i) => {
    const px = xFor(i);
    const py = yWin(h.winRate);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  for (const [color, value, yFn] of [
    ["#e7b44c", "lossP", yLoss],
    ["#4ecb8f", "winRate", yWin],
  ]) {
    ctx.fillStyle = color;
    history.forEach((h, i) => {
      ctx.beginPath();
      ctx.arc(xFor(i), yFn(h[value]), 3, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  ctx.fillStyle = "rgba(152,161,178,.75)";
  ctx.textAlign = "center";
  const stride = chartLabelStride(n, plotW);
  let lastLabel = -Infinity;
  history.forEach((h, i) => {
    const isLast = i === n - 1;
    const farEnough = i - lastLabel >= Math.max(2, Math.floor(stride * 0.6));
    if (i % stride !== 0 && !(isLast && farEnough)) return;
    ctx.fillText(`gen ${h.generation ?? i + 1}`, xFor(i), H - 9);
    lastLabel = i;
  });

}

/* ------------------------------------------------------------------ */
/* Training                                                            */
/* ------------------------------------------------------------------ */

function handleProgress(p) {
  if (p.phase === "self-play") {
    setBar("gameBar", p.games ? p.game / p.games : 0);
    setBar("trainBar", 0);
    updateStats({ gen: p.generation, samples: p.samples });
  } else if (p.phase === "train") {
    setBar("gameBar", 1);
    setBar("trainBar", ((p.epoch - 1) + p.batch / Math.max(1, p.batches)) / Math.max(1, p.epochs));
    updateStats({
      gen: p.generation,
      lossP: p.lossP,
      lossV: p.lossV,
      accuracy: p.accuracy,
    });
  }
  $("elapsed").textContent = fmtTime(p.elapsed ?? Date.now() - startedAt);
}

function updateSelfPlayStats(sp, gen) {
  if (!sp) return;
  const avg = sp.avgScore ?? 0;
  $("spAvg").textContent = avg.toFixed(1);
  $("spAvg").className = avg < 0 ? "neg" : "";

  const genAvg = gen?.avgScore;
  $("spGen").textContent = genAvg == null ? "—" : genAvg.toFixed(1);
  $("spGen").className = genAvg != null && genAvg < 0 ? "neg" : "";

  $("spDraws").textContent = (sp.draws ?? 0).toLocaleString();
  $("spGames").textContent = (sp.games ?? 0).toLocaleString();

  const top = (sp.routeCounts ?? [])
    .map((n, id) => ({ n, id }))
    .filter((x) => x.n > 0)
    .sort((a, b) => b.n - a.n || a.id - b.id)
    .slice(0, 5);

  if (!top.length) {
    $("roadList").innerHTML = '<li class="empty">No roads claimed yet.</li>';
    return;
  }
  const max = top[0].n || 1;
  $("roadList").innerHTML = top.map(({ n, id }) => {
    const r = ROUTES[id];
    const name = `${CITIES[r.a].name} – ${CITIES[r.b].name}`;
    return `<li><span class="rname">${name}</span>`
      + `<span class="rbar"><i style="width:${Math.max(6, (n / max) * 100)}%"></i></span>`
      + `<span class="rcount">${n}</span></li>`;
  }).join("");
}

function handleGeneration(g) {
  history.push(g);
  drawChart();
  if (g.selfPlay) updateSelfPlayStats(g.selfPlay, g.selfPlayGeneration);
  updateStats({
    gen: g.generation,
    samples: g.samples,
    lossP: g.lossP,
    lossV: g.lossV,
    accuracy: g.accuracy,
    winRate: g.winRate,
  });
}

function handleDone({ stopped, model, best, elapsed, generationsTrained, finalModel }) {
  lastModel = model;
  lastBest = best;
  lastGenerations = generationsTrained ?? 0;
  const resume = finalModel ?? model;
  if (resume) {
    continuation = {
      model: resume,
      meta: { generations: lastGenerations, hidden: resume.hidden },
      storage: "session",
    };
    adoptDefaultHidden(resume.hidden);
    updateDefaultNote();
  }
  $("elapsed").textContent = fmtTime(elapsed);
  setBar("gameBar", stopped ? 0 : 1);
  setBar("trainBar", stopped ? 0 : 1);
  setPhase(stopped ? "Stopped" : "Finished");
  logLine(stopped ? "Stopped by user." : `Finished in ${fmtTime(elapsed)}.`);
  if (best) {
    logLine(`Best: generation ${best.generation} · ${(best.winRate * 100).toFixed(0)}% vs heuristic · policy ${best.lossP.toFixed(3)}`);
  }
  logLine("Model ready — Download it, or click Make default.");
}

function handleError(err) {
  logLine(`Error: ${err.message}`, true);
  setPhase("Error — see log");
}

const TRAINER_HOOKS = {
  onStatus: (text) => setPhase(text),
  onLog: (text) => logLine(text),
  onProgress: handleProgress,
  onGeneration: handleGeneration,
  onDone: handleDone,
  onError: handleError,
};

async function start() {
  if (running) return;
  await defaultReady;
  const config = readConfig();
  const startFrom = continuation ?? savedDefault;
  if (startFrom) {
    config.initialModel = startFrom.model;
    config.hidden = startFrom.model.hidden;
    adoptDefaultHidden(config.hidden);
  }
  const baseGenerations = Number(
    startFrom?.meta?.generations
      ?? startFrom?.meta?.generation
      ?? startFrom?.model?.generations
      ?? 0,
  ) || 0;
  config.startGeneration = baseGenerations;
  lastGenerations = baseGenerations;
  lastConfig = config;
  history = [];
  lastModel = null;
  lastBest = null;
  running = true;
  startedAt = Date.now();
  $("log").textContent = "";
  $("elapsed").textContent = "0s";
  ["statGen", "statSamples", "statPLoss", "statVLoss", "statAcc", "statWin", "spAvg", "spGen", "spDraws", "spGames"].forEach((id) => {
    $(id).textContent = "—";
    $(id).className = "";
  });
  $("roadList").innerHTML = '<li class="empty">No roads claimed yet.</li>';
  setBar("gameBar", 0);
  setBar("trainBar", 0);
  drawChart();
  setRunningUI(true);
  setPhase("Starting…");

  logLine(`Training ${VARIANTS[config.variant].name} · ${config.players} players · ${config.gamesPerGen} games/gen`);
  const startKind = startFrom?.storage === "session"
    ? "last run"
    : startFrom?.storage === "bundled"
      ? "bundled default"
      : startFrom?.storage === "file"
        ? "loaded model"
        : "saved default";
  logLine(config.initialModel
    ? `Starting weights: ${startKind} (hidden ${config.initialModel.hidden}${baseGenerations ? `, ${baseGenerations} generation(s) so far` : ""}).`
    : "Starting weights: random initialization.");
  logLine(baseGenerations
    ? `Generation counter continues at ${baseGenerations + 1}.`
    : "Starting generation count at 1.");
  logLine(`Net ${config.hidden} hidden units · ${config.epochs} epochs · lr ${config.lr}`);
  logLine(`CPU: ${config.workers} worker thread(s) · ${navigator.hardwareConcurrency ?? 1} logical core(s).`);
  logLine(`Seat evaluation against the heuristic with ε=${config.evalEpsilon}`);

  timer = setInterval(() => {
    $("elapsed").textContent = fmtTime(Date.now() - startedAt);
  }, 500);

  const useWorkers = config.workers > 1 && !!globalThis.TTR_WORKER_SOURCE_B64;
  if (config.workers > 1 && !useWorkers) {
    logLine("Worker bundle unavailable — training on one thread. Run npm run build.", true);
  }

  try {
    trainer = useWorkers
      ? new ParallelTrainer(config, TRAINER_HOOKS)
      : new SelfPlayTrainer(config, TRAINER_HOOKS);
  } catch (err) {
    running = false;
    if (timer) { clearInterval(timer); timer = null; }
    setRunningUI(false);
    logLine(`Error: ${err.message}`, true);
    setPhase("Error — see log");
    return;
  }

  await trainer.run();
  running = false;
  clearInterval(timer);
  timer = null;
  setRunningUI(false);
}

/* ------------------------------------------------------------------ */
/* Wiring                                                              */
/* ------------------------------------------------------------------ */

$("cfgVariant").innerHTML = VARIANT_ORDER
  .map((v) => `<option value="${v}">${VARIANTS[v].name} (${VARIANTS[v].tickets.length} tickets)</option>`)
  .join("");

$("cfgPreset").addEventListener("change", () => {
  if ($("cfgPreset").value !== "custom") applyPreset($("cfgPreset").value);
});

document.querySelectorAll(".setup input, .setup select").forEach((node) => {
  if (node.id === "cfgPreset") return;
  node.addEventListener("change", markCustom);
});

$("startBtn").addEventListener("click", () => { start(); });

$("pauseBtn").addEventListener("click", () => {
  if (!trainer || !running) return;
  if (trainer.paused) {
    trainer.resume();
    $("pauseBtn").textContent = "Pause";
    setPhase("Resumed");
  } else {
    trainer.pause();
    $("pauseBtn").textContent = "Resume";
    setPhase("Paused");
  }
});

$("stopBtn").addEventListener("click", () => {
  if (!trainer || !running) return;
  $("stopBtn").disabled = true;
  setPhase("Stopping…");
  trainer.stop();
});

$("defaultBtn").addEventListener("click", () => { makeDefault(); });
$("forgetDefault").addEventListener("click", () => { forgetDefault(); });

$("importBtn").addEventListener("click", () => $("modelFile").click());
$("modelFile").addEventListener("change", async () => {
  const input = $("modelFile");
  const file = input.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const model = JSON.parse(text);
    TinyNet.fromJSON(model); // validate shape before storing
    if (model.obsSize !== OBS_SIZE || model.actionCount !== ACTION_COUNT) {
      throw new Error(`model expects ${model.obsSize} observations / ${model.actionCount} actions`);
    }
    const meta = {
      source: file.name,
      hidden: model.hidden,
      variant: savedDefault?.meta?.variant ?? null,
      savedAt: new Date().toISOString(),
    };
    const storage = await saveDefaultModel(model, meta);
    savedDefault = { model, meta, storage };
    continuation = savedDefault;
    adoptDefaultHidden(model.hidden);
    updateDefaultNote();
    notifyOpener({ type: "ttr-default-model", model, meta });
    logLine(`Loaded ${file.name} as the default (${storage}).`);
    setPhase("Default model loaded");
  } catch (err) {
    logLine(`Could not load the model: ${err.message}`, true);
    setPhase("Could not load model — see log");
  } finally {
    input.value = "";
  }
});

$("downloadBtn").addEventListener("click", () => {
  if (!lastModel) return;
  const variant = lastConfig?.variant ?? "usa";
  const gen = lastBest?.generation ?? "final";
  const blob = new Blob([JSON.stringify(lastModel, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `ttr-${variant}-gen${gen}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
});

window.addEventListener("beforeunload", (e) => {
  if (!running) return;
  e.preventDefault();
  e.returnValue = "";
});

initWorkerSelect();
if (window.parent && window.parent !== window) {
  const back = document.querySelector(".topbar > a");
  if (back) back.style.display = "none";
}

applyPreset("standard");
updateDefaultNote();
drawChart();
defaultReady = initDefault();
