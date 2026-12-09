# Roadmap

Status legend: **Done** · **Next** · **Later** · **Idea**

Last updated after the browser self-play trainer.

---

## Done

### Engine
- [x] Deterministic, cloneable rules engine (`createGame`, `applyAction`, `legalActions`, `isTerminal`)
- [x] 2–5 players, 45 trains, 110 train cards, locomotive wilds, deck reshuffle
- [x] Face-up locomotive ends the turn; 3-locomotive row redeal; opening-hand mulligan
- [x] Double-route restriction for 2–3 players
- [x] Grey-route auto-payment (most plentiful colour, then locomotives)
- [x] Final round trigger at ≤2 trains, equal turns, longest continuous path
- [x] Ticket completion/penalty scoring, Globetrotter bonus, tie handling
- [x] Returned tickets go under the deck (official behaviour)
- [x] USA, USA 1910, Big Cities and Mega Game variants
- [x] Exact expansion ticket decks and revised ticket values
- [x] Full state ↔ JSON save/restore with validation
- [x] Scenario format: known information + unknown counts, inferred deck remainder
- [x] `informationState()`: viewer knowledge vs hidden zones
- [x] `determinize()`: resample hidden cards/tickets while keeping public info and viewer knowledge fixed

### Browser game
- [x] Self-contained `index.html` (open from disk, no server)
- [x] Real USA map: 36 cities, 100 route slots, parallel routes, labelled board
- [x] Claim-route highlighting, hover/tooltips, keyboard activation
- [x] Hand, face-up row, blind draw, destination-ticket picker, ticket list, log
- [x] Variant picker with rule summaries
- [x] Opponent count and Easy/Normal/Hard skill selection
- [x] Reproducible seeds, AI-vs-AI spectator mode
- [x] Final-scoring table with route/ticket/bonus breakdown
- [x] Responsive layout and modal fallbacks on short screens
- [x] **Position editor**: edit a scenario (known/unknown) or the exact full state, validate and apply mid-game or from setup
- [x] Link from the start screen to the standalone trainer

### AI
- [x] Ticket-aware heuristic bot (frontier search, compatibility-aware drafts, focus on one ticket)
- [x] PUCT MCTS with heuristic rollouts and optional policy/value hooks
- [x] Dependency-free inference for exported JSON models
- [x] Fast rollout policy and state evaluation

### Training
- [x] Fixed observation tensor (2649 floats) with ticket-set and player-count one-hots, own tickets/hand, board state
- [x] Fixed action space (138 actions), 5-bit ticket-keep masks covering Mega
- [x] Self-play dataset generator (gzipped JSONL, rank rewards, score margin)
- [x] PyTorch policy/value MLP trainer with masked policy loss
- [x] JSON weight export compatible with `src/ai/nn.js`
- [x] Determinization API ready for imperfect-information search
- [x] In-browser MLP (manual backprop + Adam) with masked policy/value heads
- [x] Standalone `train.html`: self-play, DAgger expert labels, live curves, pause/stop, model download
- [x] Persistent default model: browser storage, file import, and optional bundled `models/default.json`
- [x] Multi-core mode: Web Worker self-play, data-parallel gradient sync, distributed evaluation, scaled learning rate
- [x] Self-play stats panel: average points, total cards drawn, most popular roads

### Tooling / quality
- [x] Single-file bundler with duplicate-symbol detection
- [x] Dev server for the module build
- [x] Ticket-data generator from the LibreLine USA map definition
- [x] 21 engine/scenario tests incl. card conservation, variant decks, determinization
- [x] Fuzz runs over every variant and player count
- [x] README, rules notes and this roadmap

---

## Next

### 1. Use the position editor for real analysis (highest value)
- [ ] Graphical editor on top of the JSON view: paint claimed routes by clicking the board, drag cards between zones, toggle ticket completion
- [ ] "Known / Unknown" inspector panel showing what the current seat knows, with one-click determinization samples
- [ ] Save/load positions to `localStorage`, export/import JSON files, shareable position codes
- [ ] Position presets (mid-game examples, tactical puzzles)

### 2. Imperfect-information MCTS
- [ ] Root determinization: sample N hidden states with `determinize()` and average search
- [ ] Information-set tree (public moves shared, private moves sampled)
- [ ] Opponent modelling from the heuristic or a trained policy
- [ ] Bench: current MCTS vs determinized MCTS on fixed scenarios

### 3. Neural network in the product
- [x] Hard mode plays the saved default model through MCTS
- [x] In-game trainer overlay; "Make default" updates the Hard opponent live
- [x] Manual "Load AI model file…" import and bundled models/default.json
- [ ] Model selection / arena: compare default, bundled and heuristic AIs
- [ ] Model card and evaluation numbers per variant

### 4. Stronger training loop
- [ ] MCTS visit-count policy targets instead of behaviour-action one-hot
- [ ] Iterated self-play → train → evaluate → repeat loop
- [ ] Replay buffer, validation split by seed, early stopping
- [ ] Elo/arena evaluation across variants and player counts
- [ ] Optional Python env wrapper (Gymnasium-style) over the JS engine or a Python port

---

## Later

- [ ] Action log + undo + replay viewer with move-by-move board states
- [ ] Statistics dashboard: score distributions, ticket completion, route usage heatmap
- [ ] Accessibility: colour-blind palette, full keyboard route navigation, screen-reader labels
- [ ] Mobile-first layout with the hand/face-up tray pinned to the bottom
- [ ] More maps: Europe, 1912, Nordic, Switzerland, UK/Pennsylvania
- [ ] Additional 1910 variants (Mystery Train as a standalone deck)
- [ ] Local hot-seat multiplayer and pass-and-play
- [ ] Online multiplayer (WebRTC or a small authoritative Node server)
- [ ] Spectator mode with AI commentary
- [ ] Deterministic benchmark suite and regression snapshots for engine changes

## Ideas

- [ ] Graph neural network over cities/routes instead of the flat board block
- [ ] Ticket embeddings trained jointly with the policy
- [ ] Curriculum learning: 2p USA → 4p USA → Mega → multi-map
- [ ] Explainable AI panel: why the bot claimed/chose a ticket
- [ ] Scenario library generated from interesting self-play games
- [ ] JSON schema for scenarios and a small CLI (`ttr validate`, `ttr simulate`)
- [ ] Native packaging (Electron/Tauri) with offline model files
