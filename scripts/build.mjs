// Bundles the modular source into self-contained pages that can be opened
// directly from disk (file://), with no server or build tooling.
//
//   node scripts/build.mjs
//
// Outputs:
//   index.html  the game
//   dev.html    module-based game entry for `npm start`
//   train.html  self-play trainer

import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dirname, "..");

const GAME_MODULES = [
  "src/engine/constants.js",
  "src/engine/map.js",
  "src/engine/tickets.js",
  "src/engine/game.js",
  "src/engine/scenario.js",
  "src/engine/encode.js",
  "src/ai/heuristic.js",
  "src/ai/mcts.js",
  "src/ai/nn.js",
  "src/ai/hard.js",
  "src/train/model-store.js",
  "src/ui/board.js",
  "src/ui/app.js",
];

const TRAIN_MODULES = [
  "src/engine/constants.js",
  "src/engine/map.js",
  "src/engine/tickets.js",
  "src/engine/game.js",
  "src/engine/encode.js",
  "src/ai/heuristic.js",
  "src/train/mlp.js",
  "src/train/selfplay-core.js",
  "src/train/model-store.js",
  "src/train/sample-codec.js",
  "src/train/trainer.js",
  "src/train/parallel-trainer.js",
  "src/train/ui.js",
];

const WORKER_MODULES = [
  "src/engine/constants.js",
  "src/engine/map.js",
  "src/engine/tickets.js",
  "src/engine/game.js",
  "src/engine/encode.js",
  "src/ai/heuristic.js",
  "src/train/mlp.js",
  "src/train/selfplay-core.js",
  "src/train/sample-codec.js",
  "src/train/worker.js",
];

const IMPORT_RE = /^import\s+[\s\S]*?from\s+['"][^'"]+['"];?[ \t]*$/gm;
const BARE_IMPORT_RE = /^import\s+['"][^'"]+['"];?[ \t]*$/gm;
const EXPORT_LIST_RE = /^export\s*\{[^}]*\};?[ \t]*$/gm;
const EXPORT_STAR_RE = /^export\s*\*\s*from\s+['"][^'"]+['"];?[ \t]*$/gm;
const EXPORT_DECL_RE = /^export\s+(?=(?:const|let|var|function|class|async)\b)/gm;
const DECL_RE = /^(?:const|let|var|function|class|async function)\s+([A-Za-z_$][\w$]*)/gm;

function stripModuleSyntax(source, file) {
  const out = source
    .replace(IMPORT_RE, "")
    .replace(BARE_IMPORT_RE, "")
    .replace(EXPORT_STAR_RE, "")
    .replace(EXPORT_LIST_RE, "")
    .replace(EXPORT_DECL_RE, "");

  if (/^\s*(?:import|export)\b/m.test(out)) {
    throw new Error(`unhandled module syntax left in ${file}`);
  }
  return out;
}

function declarations(source) {
  const names = [];
  for (const m of source.matchAll(DECL_RE)) names.push(m[1]);
  return names;
}

async function bundleModules(modules) {
  const seen = new Map();
  const chunks = [];
  for (const rel of modules) {
    const raw = await readFile(resolve(ROOT, rel), "utf8");
    const js = stripModuleSyntax(raw, rel);
    for (const name of declarations(js)) {
      if (seen.has(name)) {
        throw new Error(`duplicate top-level declaration "${name}" in ${rel} (also ${seen.get(name)})`);
      }
      seen.set(name, rel);
    }
    chunks.push(`/* ---- ${rel} ---- */\n${js.trim()}`);
  }
  const js = `(() => {\n"use strict";\n\n${chunks.join("\n\n")}\n})();`;
  return { js: js.replace(/<\/script/gi, "<\\/script"), count: seen.size };
}

const favicon = (emoji) => `<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>${emoji}</text></svg>" />`;

// Optional repository default. Save a downloaded model as models/default.json
// and rebuild to ship it with both index.html and train.html. In the game it is
// the starting Hard opponent when browser storage has no saved default.
let bundledDefault = "";
try {
  const raw = await readFile(resolve(ROOT, "models/default.json"), "utf8");
  const parsed = JSON.parse(raw);
  if (parsed?.format !== "ttr-policy-value-mlp-v1") {
    throw new Error("missing format: ttr-policy-value-mlp-v1");
  }
  bundledDefault = `/* bundled models/default.json */\nglobalThis.TTR_BUNDLED_DEFAULT_MODEL = ${raw};\n`;
  console.log(`bundled models/default.json (${(Buffer.byteLength(raw) / 1024).toFixed(1)} KB)`);
} catch (err) {
  if (err.code !== "ENOENT") throw new Error(`models/default.json: ${err.message}`);
}

/* ---- game ---- */
const gameShell = await readFile(resolve(ROOT, "src/ui/shell.html"), "utf8");
const gameCss = await readFile(resolve(ROOT, "src/ui/styles.css"), "utf8");
const game = await bundleModules(GAME_MODULES);

const built = gameShell
  .replace("<!--HEAD-->", `${favicon("🚂")}\n  <style>\n${gameCss}\n  </style>`)
  .replace("<!--SCRIPT-->", `<script>\n${bundledDefault}${game.js}\n  </script>`);

const dev = gameShell
  .replace("<!--HEAD-->", '<link rel="stylesheet" href="./src/ui/styles.css" />')
  .replace("<!--SCRIPT-->", '<script type="module" src="./src/ui/app.js"></script>');

/* ---- trainer ---- */
const trainShell = await readFile(resolve(ROOT, "src/train/train-shell.html"), "utf8");
const trainCss = await readFile(resolve(ROOT, "src/train/train.css"), "utf8");
const train = await bundleModules(TRAIN_MODULES);
const worker = await bundleModules(WORKER_MODULES);
const workerSource = `globalThis.TTR_WORKER_SOURCE_B64 = "${Buffer.from(worker.js, "utf8").toString("base64")}";\n`;

const trainHtml = trainShell
  .replace("<!--HEAD-->", `${favicon("🧠")}\n  <style>\n${trainCss}\n  </style>`)
  .replace("<!--SCRIPT-->", `<script>\n${workerSource}${bundledDefault}${train.js}\n  </script>`);

await writeFile(resolve(ROOT, "index.html"), built);
await writeFile(resolve(ROOT, "dev.html"), dev);
await writeFile(resolve(ROOT, "train.html"), trainHtml);

const kb = (s) => `${(Buffer.byteLength(s) / 1024).toFixed(1)} KB`;
console.log(`index.html  ${kb(built)}  (self-contained game)`);
console.log(`dev.html    ${kb(dev)}  (modules, needs a server)`);
console.log(`train.html  ${kb(trainHtml)}  (self-contained trainer)`);
console.log(`symbols     game ${game.count}, trainer ${train.count}, worker ${worker.count}`);
