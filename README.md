# Ticket to Ride — engine, browser game, and self-play lab

A complete Ticket to Ride (USA) implementation with the **1910**, **Big Cities**
and **Mega Game** variants, built as a reinforcement-learning environment:

- a deterministic rules engine that runs in the browser **and** in Node,
- a self-contained `index.html` you can double-click — no server, no build step,
- a fixed observation tensor and fixed action space for reinforcement learning,
- heuristic and MCTS opponents, plus a self-play data generator,
- a small PyTorch trainer that exports weights for the browser runtime,
- a self-contained `train.html` that trains a policy/value net on self-play in the browser,
- a position editor that can set the board and author known vs unknown information,
- `determinize()` for sampling hidden cards/tickets for imperfect-information search.

The board is the real USA map: 36 cities, 100 route slots (including double
routes), 110 train cards, and the four official destination-ticket decks
(30 / 35 / 35 / 69 tickets).

---

## Play it

**Double-click `index.html`.** That file contains the CSS and the entire bundled
game, so it works from `file://` with no network access.

Choose a ticket set, 1–3 opponents and a skill level, then play — or pick
**Watch AI vs AI** to let the bots play every seat (handy as a demo and as an
end-to-end test). Click a glowing route to claim it, click a face-up card or
*Draw blind* to take cards, and use *Draw* for destination tickets. The
**Position** button (or *Set up a custom board / known information* on the start
screen) opens the state editor described below.

| Ticket set | Deck | Opening draft | Ticket draw | Bonuses |
|---|---|---|---|---|
| **USA** | 30 | 3, keep 2+ | 3, keep 1+ | Longest route +10 |
| **USA 1910** | 35 | 3, keep 2+ | 3, keep 1+ | Most tickets +15 (Globetrotter) |
| **Big Cities** | 35 | 4, keep 2+ | 4, keep 1+ | none |
| **Mega Game** | 69 | 5, keep 3+ | 4, keep 1+ | Longest +10 **and** Most tickets +15 |

Ticket sets and values follow the official expansion (Mega and Big Cities use
the four revised base-ticket values: Los Angeles–Miami 19, Los Angeles–New York
20, Seattle–New York 20, Sault Ste. Marie–Oklahoma City 8). Unkept tickets return
under the deck, as in the official rules.

### Development

The modular source lives in `src/`. `index.html` and `dev.html` are generated:

```bash
npm start          # serves dev.html (ES modules) at http://localhost:5173
npm run build      # regenerates index.html (inlined) and dev.html
npm test           # engine invariants, variants, and random full games
```

`dev.html` uses ES modules and needs a local server; `index.html` does not.

---

## Rules implemented

Standard USA rules for every variant:

- 2–5 players, 45 trains each, 110 train cards (12 per colour + 14 locomotives).
- Each turn: draw two train cards, claim one route, or draw destination tickets.
- A face-up locomotive is the only card you draw that turn.
- Locomotives are wild; claiming a grey route spends your *most plentiful* colour
  (automatic choice — see below).
- Double routes may both be used in 4–5 player games, only one in 2–3 player games.
- A player at 2 trains or fewer triggers the final round; everyone gets equal turns.
- Final scoring: route points + completed tickets − missed tickets + variant bonuses.

Deliberate simplifications, for a clean RL environment:

- No stations, no Mystery Train *route* cards beyond their inclusion in Mega.
- When claiming a grey route, the engine automatically spends the colour you hold
  most of, then locomotives. The real game lets you choose; this keeps the action
  space fixed (see below).
- The initial hand mulligan (3+ locomotives) is applied automatically.
- Discarded train cards are reshuffled when the deck runs out.

---

## AI / training architecture

Everything a policy needs is in two functions:

```js
import { encodeObservation, OBS_SIZE } from "./src/engine/encode.js";
import { legalActions, actionMask, applyAction } from "./src/engine/game.js";

const obs = encodeObservation(state, playerIdx); // Float32Array(2649)
const mask = actionMask(state);                  // Uint8Array(138)
const next = applyAction(state, action);         // pure: state is cloned
```

### Observation (`src/engine/encode.js`)

`OBS_SIZE = 2649`, derived from the map and constants so it never drifts:

| Block | Size | Contents |
|---|---|---|
| turn indicator | 5 | current player one-hot |
| player stats | 20 | trains, score, hand size, ticket count per seat |
| phase | 5 | draft / main / drawing / tickets / game over |
| variant | 4 | USA / 1910 / Big Cities / Mega (ticket set) |
| player count | 4 | 2–5 players one-hot |
| globals | 7 | cards drawn, deck/discard size, face-up locos, final round, turn |
| own hand | 9 | counts per colour + locomotives |
| own tickets | 760 | 20 slots × (present, points, 36-city multi-hot) |
| board | 1600 | 100 routes × (owner one-hot 6, colour one-hot 9, length) |
| face-up row | 45 | 5 slots × 9 card types |
| pending tickets | 190 | 5 slots × (present, points, 36-city multi-hot) |

Both the **ticket set** (variant) and the **number of players** are explicit
one-hot model inputs, so one network can be reused across variants and table
sizes.

Hidden information is **not** encoded: opponents' hands, deck order and the
ticket deck stay private. This makes the encoding valid for imperfect-information
self-play.

### Action space (`src/engine/game.js`)

Always 138 actions, whatever the state or variant:

| Indices | Action |
|---|---|
| 0–4 | take face-up card slot `i` |
| 5 | draw blind from the deck |
| 6–105 | claim route `i` |
| 106 | draw destination tickets |
| 107–137 | keep ticket subset `mask-1`, a 5-bit mask (1..31) |

The 5-bit mask covers Mega's five-ticket opening; smaller variants simply never
enable the higher bits. Illegal actions are disabled through `actionMask`, so the
policy can softmax over legal indices.

### Positions, known and unknown information

`src/engine/scenario.js` can capture and rebuild any position. A **scenario**
names everything a seat knows and gives hidden zones as counts:

```json
{
  "variant": "usa",
  "viewer": 0,
  "current": 0,
  "phase": "main",
  "players": [
    { "name": "You", "trains": 30, "score": 20,
      "hand": { "red": 3, "loco": 1 },
      "tickets": [{ "from": "Boston", "to": "Miami", "points": 12 }] },
    { "name": "Ada", "trains": 28, "score": 25,
      "hand": { "count": 5 }, "tickets": { "count": 2 } }
  ],
  "claimed": [{ "from": "New York", "to": "Boston", "color": "yellow", "owner": 0 }],
  "faceUp": ["red", "blue", "loco", "white", "black"]
}
```

- Named cards are known; `{ "count": n }` is unknown and gets sampled from the
  remaining pool (`{ "count": n, "known": {...} }` mixes both).
- If `deck` / `ticketDeck` are omitted, all unnamed cards/tickets go there.
- `claimed` uses human-readable city names and colours, with `slot` for parallel routes.
- `stateFromScenario(scenario)` returns a concrete, validated state.
- `stateToJSON` / `stateFromJSON` round-trip an exact position (including deck
  order) for save files and replays.
- `informationState(state, viewer)` returns what that seat knows and the counts
  it does not.
- `determinize(state, viewer, rng)` resamples every hidden zone while keeping
  the viewer's hand/tickets and all public information fixed.

The browser **Position** editor exposes both the scenario view (known + unknown)
and the exact full state as editable JSON, validates it, and continues play from
the applied position.

```js
import { scenarioFromState, stateFromScenario, informationState, determinize } from "./src/engine/scenario.js";

const scenario = scenarioFromState(state, 0);        // hides what seat 0 cannot see
const rebuilt = stateFromScenario(scenario);          // samples the unknown zones
const belief = informationState(state, 0);            // known vs unknown summary
const sample = determinize(state, 0, Math.random);    // another consistent world
```

### Train in the browser (no tools)

**Double-click `train.html`.** Choose a preset (quick ~10 s, standard ~1 min,
deep ~5–8 min), then press *Start training*. Everything happens in the page:

- **CPU workers**: by default one worker per logical core; self-play and
  gradient computation are spread across them and gradients are synchronised
  every step (effective batch = batch × workers, learning rate scaled mildly),
- self-play games are generated with the heuristic bot and ε-exploration,
- every visited state is labelled with the expert heuristic action (DAgger),
- a 1-hidden-layer MLP with masked policy and `tanh` value heads is trained
  with Adam on those decisions,
- the current net then plays a seeded match against the heuristic,
- loss, accuracy, win rate and curves are updated live; you can pause, resume,
  stop, or let all generations finish,
- a self-play stats panel shows average final points per player, the latest
  generation's average, total train cards drawn and the most frequently claimed
  roads for the whole run (scores include ticket penalties and can be negative),
- **Download model.json** exports the best generation in the exact format read
  by `src/ai/nn.js`.

The browser trainer uses `src/train/mlp.js` (forward/backward/Adam),
`selfplay-core.js` (games, rewards, evaluation), `trainer.js` (sequential loop),
`parallel-trainer.js` + `worker.js` (multi-core gradient sync), `sample-codec.js`
(transferable batches) and `model-store.js` (default model persistence).
Choose **CPU workers → 1** for the single-threaded trainer; **Auto** uses
`navigator.hardwareConcurrency` workers.

#### Where the new model goes

- **Make default** stores the current best model in the browser (IndexedDB,
  localStorage fallback). Future runs — including after a reload — start from
  it, and the hidden-size selector locks to that model. If the trainer was
  opened from the game, the new default is also sent straight to the game:
  **Hard mode switches to it immediately**.
- **Use file…** loads a downloaded `model.json` and saves it the same way.
- For a portable, repo-wide default, save the model as `models/default.json`
  and run `npm run build`. It is embedded into `train.html` and used whenever
  the browser has no saved default.
- **Forget** clears the browser-saved default and falls back to the bundled
  model (or random weights if none).
- Generation numbers are **cumulative** and saved in the model metadata. If you
  resume from a saved default that has already trained 20 generations, the next
  run starts at generation 21, and saving updates the total.
- Pressing **Start training** again without clicking Make default resumes the
  **final model from the last run** (and its generation count). Make default,
  Use file… or Forget changes what the next run starts from.
- In the game, Hard mode uses the default model when available (priors + value
  inside MCTS) and falls back to plain MCTS otherwise. The **Train the Hard AI**
  button opens the trainer in an overlay so saved defaults update the opponent
  live; **Load AI model file…** imports a downloaded model manually.

So: no manual file placement is needed for the button; browser storage is
automatic. Use `models/default.json` only if you want the starting model to
ship with the page for everyone.

### Self-play data

```bash
node src/train/selfplay.mjs --games 50 --players 4 --variant mega \
    --out data/selfplay-mega.jsonl.gz
```

This plays heuristic-vs-heuristic games (with ε-exploration) and writes gzipped
JSONL:

```jsonc
// line 1
{"type":"meta","obsSize":2649,"actionCount":138,"players":4,"variant":"mega",...}
// each decision
{"obs":"<base64 float32>","mask":"<base64 uint8>","action":42,
 "player":1,"turn":17,"phase":"main","z":1,"margin":0.63}
```

`z` is the terminal rank reward (+1 win, 0 draw/shared win, −1 loss) and `margin`
is the score difference normalised to roughly [−1, 1].

### Train a network

```bash
python3 -m pip install torch numpy
python3 train/train_nn.py --data data/selfplay-mega.jsonl.gz --epochs 20 \
    --hidden 256 --export data/model.json
```

The model is a 2-layer ReLU MLP with a masked policy head and a `tanh` value
head. Training uses cross-entropy on the chosen action + MSE against `z`.

### Use the network in the browser / MCTS

`src/ai/nn.js` contains a dependency-free forward pass for the exported JSON:

```js
import { mctsAction } from "./src/ai/mcts.js";
import { modelFromJSON, nnEvaluator } from "./src/ai/nn.js";

const model = modelFromJSON(await (await fetch("./data/model.json")).text());
const brain = nnEvaluator(model);

const actionIndex = mctsAction(state, {
  priors: brain.priors,     // Float32Array(138), masked
  evaluator: brain.value,   // number in [−1, 1]
  iterations: 400,
  maxRollout: 24,
});
```

`mctsAction` accepts those two hooks; without them it falls back to uniform
priors and the heuristic evaluator. `fetch` needs the dev server (`npm start`);
for a fully offline net, inline the JSON into the build. Model JSON is plain
arrays, so that is a one-line change in `scripts/build.mjs`.

### What to improve next

- Use MCTS visit distributions as policy targets instead of the behaviour action.
- Run MCTS over several `determinize()` samples at the root.
- Add an information-set tree so public moves are shared across sampled worlds.
- Replace the MLP with a graph network over the route graph; the 1600-dim board
  block is deliberately simple.
- Curriculum: train on 2 players first, then 3–5, and on USA before Mega.
- Mix variants in one training set — the observation includes the variant.

---

## Project layout

```
index.html              self-contained game (open directly)
train.html              self-contained browser trainer (open directly)
dev.html                module-based dev entry (needs npm start)
src/engine/
  map.js                cities, 100 routes, base ticket list
  tickets.js            USA / 1910 / Big Cities / Mega decks + variant rules
  constants.js          colours, deck sizes, scoring table, tensor sizes
  game.js               createGame / applyAction / legalActions / scoring
  encode.js             2649-float observation + 138-action mask
  scenario.js           save/load, known/unknown scenarios, determinization
src/ai/hard.js          wraps a trained model as the Hard MCTS opponent
src/ai/
  heuristic.js          baseline bot + rollout policy + ticket-aware planning
  mcts.js               PUCT search (optional NN priors/value)
  nn.js                 JSON model inference
src/train/
  mlp.js                MLP with manual backprop + Adam, JSON export
  selfplay-core.js      game collection, rewards, seat evaluation
  trainer.js            single-threaded generation/training/evaluation loop
  parallel-trainer.js   worker pool, data-parallel gradient sync
  worker.js             worker entry: self-play, gradients, evaluation
  sample-codec.js       transferable sample buffers
  model-store.js        IndexedDB/localStorage default-model persistence
  ui.js                 browser trainer controller
src/ui/                 board renderer, controller, styles, shell
models/README.md        how to ship models/default.json
src/train/selfplay.mjs  gzipped self-play dataset generator (CLI)
train/train_nn.py       PyTorch trainer + JSON exporter
tests/                   engine, variant and scenario/determinization tests
ROADMAP.md              shipped features and planned work
scripts/build.mjs       inlines modules into index.html
scripts/gen-tickets.mjs regenerates expansion ticket data
scripts/serve.mjs       dev static server
```

## Tests

```bash
npm test
```

Checks setup deals, fixed action-space alignment, expansion ticket decks,
Mega/Big Cities draft rules, double-route restrictions, card conservation across
thousands of actions, Globetrotter/longest-route scoring, scenario
authoring/determinization, MLP training/export, and that random games in every
variant terminate with consistent scoring.

## Notes

Board data comes from the public USA map layout
([Rob217/TicketToRideAnalysis](https://github.com/Rob217/TicketToRideAnalysis));
expansion ticket sets and variant rules were generated from
[LibreLine](https://github.com/tallguy-h/LibreLine)'s USA map definition, which
mirrors the official digital edition. Ticket to Ride is a trademark of Days of
Wonder; this project is an unofficial implementation for learning and research.
