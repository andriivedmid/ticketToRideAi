// Controller for the standalone self-play training page.

import { VARIANTS, VARIANT_ORDER } from "../engine/tickets.js";
import { SelfPlayTrainer } from "./trainer.js";

const $ = (id) => document.getElementById(id);

const PRESETS = {
  quick: { gamesPerGen: 8, generations: 2, epochs: 2, hidden: 64, batch: 32, lr: 0.0015, evalGames: 8 },
  standard: { gamesPerGen: 24, generations: 5, epochs: 5, hidden: 96, batch: 32, lr: 0.0015, evalGames: 16 },
  deep: { gamesPerGen: 40, generations: 10, epochs: 8, hidden: 128, batch: 32, lr: 0.001, evalGames: 24 },
};

let trainer = null;
let running = false;
let history = [];
let lastModel = null;
let lastBest = null;
let lastConfig = null;
let startedAt = 0;
let timer = null;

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

function readConfig() {
  const num = (id, fallback) => {
    const v = Number($(id).value);
    return Number.isFinite(v) ? v : fallback;
  };
  return {
    variant: $("cfgVariant").value,
    players: Number($("cfgPlayers").value),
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
  $("pauseBtn").textContent = "Pause";
  document.querySelectorAll(".setup input, .setup select").forEach((node) => {
    if (node.id !== "cfgPreset") node.disabled = isRunning;
  });
  $("cfgPreset").disabled = isRunning;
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

function drawChart() {
  const canvas = $("chart");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const padL = 50;
  const padR = 20;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.clearRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(255,255,255,.07)";
  ctx.lineWidth = 1;
  ctx.font = "11px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.textAlign = "right";
  ctx.fillStyle = "rgba(152,161,178,.75)";
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${100 - i * 25}%`, padL - 8, y + 4);
  }

  if (!history.length) {
    ctx.fillStyle = "rgba(152,161,178,.7)";
    ctx.textAlign = "center";
    ctx.fillText("Start training to see the learning curves.", padL + plotW / 2, padT + plotH / 2);
    return;
  }

  const n = history.length;
  const maxLoss = Math.max(1, ...history.map((h) => h.lossP));
  const xFor = (i) => (n === 1 ? padL + plotW / 2 : padL + (plotW * i) / (n - 1));
  const yWin = (v) => padT + plotH * (1 - Math.max(0, Math.min(1, v)));
  const yLoss = (v) => padT + plotH * (1 - Math.max(0, Math.min(1, v / maxLoss)));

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
  history.forEach((h, i) => ctx.fillText(`gen ${h.generation}`, xFor(i), H - 9));

  ctx.textAlign = "left";
  ctx.fillStyle = "rgba(231,180,76,.75)";
  ctx.fillText(`loss scale 0–${maxLoss.toFixed(1)}`, padL, padT - 4);
}

/* ------------------------------------------------------------------ */
/* Training                                                            */
/* ------------------------------------------------------------------ */

async function start() {
  if (running) return;
  const config = readConfig();
  lastConfig = config;
  history = [];
  lastModel = null;
  lastBest = null;
  running = true;
  startedAt = Date.now();
  $("log").textContent = "";
  $("elapsed").textContent = "0s";
  ["statGen", "statSamples", "statPLoss", "statVLoss", "statAcc", "statWin"].forEach((id) => {
    $(id).textContent = "—";
    $(id).className = "";
  });
  setBar("gameBar", 0);
  setBar("trainBar", 0);
  drawChart();
  setRunningUI(true);
  setPhase("Starting…");

  logLine(`Training ${VARIANTS[config.variant].name} · ${config.players} players · ${config.gamesPerGen} games/gen`);
  logLine(`Net ${config.hidden} hidden units · ${config.epochs} epochs · lr ${config.lr}`);
  logLine(`Seat evaluation against the heuristic with ε=${config.evalEpsilon}`);

  timer = setInterval(() => {
    $("elapsed").textContent = fmtTime(Date.now() - startedAt);
  }, 500);

  trainer = new SelfPlayTrainer(config, {
    onStatus: (text) => setPhase(text),
    onLog: (text) => logLine(text),

    onProgress: (p) => {
      if (p.phase === "self-play") {
        setBar("gameBar", p.game / p.games);
        setBar("trainBar", 0);
        updateStats({ gen: p.generation, samples: p.samples });
      } else if (p.phase === "train") {
        setBar("gameBar", 1);
        setBar("trainBar", ((p.epoch - 1) + p.batch / p.batches) / p.epochs);
        updateStats({
          gen: p.generation,
          lossP: p.lossP,
          lossV: p.lossV,
          accuracy: p.accuracy,
        });
      }
      $("elapsed").textContent = fmtTime(p.elapsed);
    },

    onGeneration: (g) => {
      history.push(g);
      drawChart();
      updateStats({
        gen: g.generation,
        samples: g.samples,
        lossP: g.lossP,
        lossV: g.lossV,
        accuracy: g.accuracy,
        winRate: g.winRate,
      });
    },

    onDone: ({ stopped, model, best, elapsed }) => {
      lastModel = model;
      lastBest = best;
      $("elapsed").textContent = fmtTime(elapsed);
      setBar("gameBar", stopped ? 0 : 1);
      setBar("trainBar", stopped ? 0 : 1);
      setPhase(stopped ? "Stopped" : "Finished");
      logLine(stopped ? "Stopped by user." : `Finished in ${fmtTime(elapsed)}.`);
      if (best) {
        logLine(`Best: generation ${best.generation} · ${(best.winRate * 100).toFixed(0)}% vs heuristic · policy ${best.lossP.toFixed(3)}`);
      }
      logLine("Model ready — use Download model.json.");
    },

    onError: (err) => {
      logLine(`Error: ${err.message}`, true);
      setPhase("Error — see log");
    },
  });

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

applyPreset("standard");
drawChart();
