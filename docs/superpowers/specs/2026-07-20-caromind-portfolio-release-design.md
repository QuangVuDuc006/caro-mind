# CaroMind AI Portfolio Release Design

**Date:** 2026-07-20  
**Status:** Approved  
**Source of truth:** `CaroMind_AI_Roadmap.md`, refined by the approved portfolio-release scope

## 1. Product Goal

CaroMind AI is a desktop Gomoku/Caro game and an explainable adversarial-search demonstration. It must support complete local play, four progressively stronger AI levels, reproducible evaluation, and visible evidence of how each AI decision was made.

The release is portfolio-ready when a user can install it with documented commands, play every supported mode through Pygame, inspect AI decisions and search metrics, run the automated tests, reproduce AI-vs-AI evaluations, and compare plain Minimax with Alpha-Beta pruning.

## 2. Release Scope

The release includes:

- A configurable square board with size 15 by default and support for size 20.
- Human vs Human, Human vs AI, and AI vs AI modes.
- Easy Random AI restricted to nearby candidate cells.
- Medium Heuristic AI with explicit attack and defense scoring.
- Hard depth-limited Minimax with Alpha-Beta pruning.
- Expert iterative deepening with move ordering, per-depth Top-K limits, deadlines, and a transposition table.
- Undo, restart, move history, win detection, and draw detection.
- A responsive Pygame interface whose game logic remains independent of Pygame.
- Candidate-score heatmaps, considered-move rankings, principal variation, and search metrics.
- JSON Lines match logging.
- Seeded, reproducible AI-vs-AI evaluation.
- Reproducible Minimax-vs-Alpha-Beta benchmarks.
- At least 30 meaningful automated tests covering rules, state, agents, search, analytics, and integration paths.
- A complete README with architecture, algorithm, installation, usage, testing, evaluation, benchmark, and limitation sections.

The release explicitly excludes MCTS, Q-Learning, deep reinforcement learning, neural policy/value networks, a web application, and online multiplayer. They remain README roadmap items only.

## 3. Rules and Product Assumptions

- Players are represented internally as `1` for X and `-1` for O; an empty cell is `0`.
- X moves first after construction and restart.
- Five or more contiguous stones in any horizontal, vertical, main-diagonal, or anti-diagonal line wins. The blocked-ends variant is excluded.
- A draw occurs when the board is full and the latest move did not win.
- Moves are zero-based `(row, col)` values internally. UI labels are one-based where shown to people.
- A move is rejected if it is out of bounds, targets an occupied cell, uses the wrong player, or occurs after a terminal result.
- Undo removes one ply in Human-vs-Human and two plies where possible in Human-vs-AI, so control normally returns to the human. In AI-vs-AI it removes one ply and pauses automatic play.
- Search never mutates the live UI state. Each AI receives a private copy and may use efficient make/undo operations within that copy.
- Deterministic tie-breaking is row-major unless an agent is explicitly randomized. Random behavior receives a seedable `random.Random` instance.
- AI deadlines are cooperative and use `time.perf_counter()`. A completed shallower iterative-deepening result is always preferred over an incomplete deeper result.

## 4. Architecture

The application uses a modular in-process architecture with four top-level packages:

```text
game        deterministic board, rules, moves, state transitions, snapshots
ai          agents, candidate generation, evaluation, search, metrics, caching
ui          Pygame event loop, layout, rendering, controls, async AI coordinator
analytics   match records, JSONL logging, tournaments, benchmarks, reports
```

`main.py` is the desktop entry point. Separate module entry points expose evaluation and benchmark commands. `config.py` contains immutable defaults and difficulty profiles without importing Pygame.

Dependency direction is one-way:

```text
ui -> analytics -> ai -> game
ui -------------> ai -> game
ui -------------------> game
```

The game package imports no AI, analytics, or UI code. The AI package imports no UI code. Analytics consumes stable game and AI interfaces. This preserves headless testing and CLI execution.

## 5. Game Domain Model

### Move

`Move` is a frozen dataclass containing `row`, `col`, and `player`. It provides a coordinate property for metrics and serialization.

### Board

`Board` owns a list-of-lists grid, occupied count, and move stack. It provides bounds and occupancy checks, `make_move`, `undo_move`, iteration over empty cells, copying, and an immutable tuple key. It does not decide turns or game modes.

The board deliberately uses native Python lists. The search design avoids copying at each node, so NumPy is not justified unless final benchmarks prove otherwise.

### Rules

Rules functions are stateless. `check_win_from` counts matching stones in both directions across each of four axes and stops at the board edge or another value. It examines only lines crossing the latest move. Draw detection checks the occupied count after confirming no win.

### GameState

`GameState` owns the board, current player, result, mode, and immutable configuration values. `make_move` validates the requested move, applies it, updates the result, and advances the turn only if play continues. `undo_move`, `restart`, `copy`, and `snapshot` provide the state lifecycle.

`GameSnapshot` is frozen and contains tuple-based cells, current player, result, mode, and move history. The UI and worker boundary use snapshots or private copies so a background search cannot race with restart or undo.

## 6. AI Interfaces and Decision Data

Every agent implements:

```python
choose_move(state: GameState) -> AIDecision
```

`AIDecision` contains:

- selected move or `None` on a terminal board;
- evaluation score;
- ranked candidate scores for heatmap and top-move display;
- completed depth;
- explored node count;
- Alpha-Beta prune count;
- transposition-table hit count;
- elapsed thinking time;
- principal variation;
- agent name and deterministic metadata.

The UI depends only on this result type, not on individual algorithms.

## 7. Candidate Generation and Evaluation

Candidate generation returns only empty cells within Chebyshev radius 1 or 2 of occupied cells. An empty board yields the center cell. Results are unique and row-major deterministic before ranking.

Immediate wins and blocks are detected before general heuristic ranking. Remaining moves receive a tactical score based on patterns along all four axes:

- five or more;
- open and half-open fours;
- open and half-open threes;
- open and half-open twos;
- intersecting threats;
- a small center and local-density preference.

Board evaluation is calculated from the requested player's perspective:

```text
score(player) - opponent_weight * score(opponent)
```

The defense weight is fixed and documented in configuration. Terminal wins use scores that dominate every non-terminal heuristic value, adjusted by ply so faster wins and slower losses are preferred.

The same explainable pattern scorer supplies Medium decisions, search leaf evaluation, candidate ordering, and heatmap values. This prevents display scores from contradicting AI behavior.

## 8. Difficulty Behavior

- **Easy:** Candidate radius 1; seeded random selection; center opening; no tree search.
- **Medium:** Candidate radius 2; immediate win, immediate block, then maximum combined attack/defense heuristic; deterministic tie-breaking.
- **Hard:** Fixed-depth search at 2 or 3 plies depending on configuration; Alpha-Beta pruning; tactical move ordering; bounded candidate count; approximately 1–2 second limit.
- **Expert:** Iterative deepening; tactical ordering; root/interior Top-K schedules; cooperative 3–5 second deadline; transposition table; last fully completed depth returned.

A plain Minimax mode exists for benchmarks and correctness comparison but is not exposed as a separate player difficulty.

## 9. Search Design

Search operates on a private `GameState` copy and recursively calls make/undo. Each node checks terminal status, depth, and deadline. Move ordering ranks immediate wins, immediate blocks, strong formations, and general heuristic scores. Top-K limits are applied by remaining depth according to configuration.

Alpha-Beta and plain Minimax share terminal evaluation, leaf evaluation, candidate generation, ordering, and deterministic tie-breaking. With pruning disabled, the same search machinery becomes plain Minimax, making equal-result benchmark assertions meaningful.

The transposition table key includes immutable board cells, player to move, and remaining depth. Entries record score, depth, bound type (`EXACT`, `LOWER`, or `UPPER`), and best move. The table is bounded and cleared or replaced between independent games to prevent uncontrolled growth.

Metrics count visited nodes, actual cutoffs, cache hits, completed depth, elapsed time, final score, chosen move, and principal variation. Candidate scores at the root are retained independently from pruned internal details.

## 10. UI and Background Work

The Pygame application uses a single event/render loop. A `ThreadPoolExecutor` with one worker runs AI computation on a private state copy. Python threads are sufficient here because searches cooperatively yield at frequent deadline checks and the UI has only one background job; a process boundary would add avoidable packaging and serialization complexity.

The window contains:

- a scalable square board;
- stone rendering and last-move highlight;
- a setup/control panel for mode, board size, side, and difficulty;
- restart, undo, pause/resume, and debug-overlay controls;
- current turn/result status;
- an AI analytics panel with the required metrics and top candidates;
- an optional translucent heatmap overlay normalized across current candidate scores.

The layout derives cell geometry from available board pixels, so both supported sizes stay aligned. AI-vs-AI runs one move at a time and remains pausable. Completion results are discarded if their position generation does not match the current game, preventing stale background moves after undo or restart.

## 11. Logging, Evaluation, and Benchmarks

Completed matches are represented by a versioned record containing a UUID, timestamp, board size, seed, player descriptions, winner/result, move list, duration, and aggregated AI metrics. `JsonlMatchLogger` appends one UTF-8 JSON object per line and creates its parent directory when needed. Logging failures are reported without corrupting game state.

The evaluation runner accepts agent specifications, game count, board size, and seed. It alternates X/O assignments, derives per-game seeds predictably, stops at a configurable move cap, and emits both machine-readable JSON and a concise console table with wins, draws, losses, average move time, nodes, and reached depth.

The benchmark runner loads fixed tactical positions and compares plain Minimax with Alpha-Beta under identical depth, candidate ordering, and Top-K settings. It verifies equal moves and scores, then reports nodes, prunes, elapsed time, and reduction percentage. Additional cases compare ordering and transposition-table toggles. Timing is informative; deterministic move/score/node relationships are the correctness assertions.

## 12. Error Handling

- Domain violations raise specific `ValueError` subclasses with stable messages suitable for tests and UI status text.
- Agent construction validates depths, time limits, radii, and Top-K values.
- Agents return no move for terminal states and never return an occupied or out-of-bounds coordinate.
- Search deadline expiration is internal control flow, not an error presented to users.
- The UI catches recoverable logging and worker failures, displays a status message, and keeps restart available.
- CLI tools return nonzero exit codes for invalid arguments or unrecoverable file errors.

## 13. Testing Strategy

Development follows red-green-refactor for game logic and AI behavior. Tests are deterministic and avoid assertions on wall-clock performance except broad deadline safety margins.

Coverage groups include:

- Board construction, move validation, copying, undo, and keys.
- Four win axes, longer-than-five wins, broken lines, edge cases, and draws.
- Game turns, terminal-state protection, undo, restart, snapshots, and all modes.
- Candidate bounds, occupancy, radius behavior, center opening, and stable ordering.
- Pattern ordering, attack/defense behavior, direct wins, direct blocks, and perspective symmetry.
- Random validity/reproducibility and heuristic tactical behavior.
- Minimax wins/blocks, Alpha-Beta equivalence, pruning reduction, deadlines, iterative deepening, Top-K, and transposition hits.
- Match serialization/logging and seeded tournament reproducibility.
- Controller-level Human-vs-AI, AI-vs-AI, restart, undo, and stale-result behavior without requiring a display.
- UI geometry and heatmap normalization as pure-function tests; a short dummy-video smoke test when Pygame is available.

The target is at least 30–50 meaningful test functions, with the final suite expected to exceed 50 because the scope spans engine, AI, analytics, and UI boundaries.

## 14. Delivery Phases and Commit Boundaries

1. **Foundation and Phase 1:** packaging metadata, configuration, Board, Rules, GameState, terminal runner, and tests.
2. **Phase 2:** Pygame rendering, controls, modes, undo/restart behavior, and UI tests.
3. **Phases 3–4:** candidate generation, Random AI, heuristic evaluation, Medium AI, visualization-ready decisions, and tests.
4. **Phases 5–6:** Minimax, Alpha-Beta, ordering, metrics, deadlines, benchmarks, and tests.
5. **Phase 7:** iterative deepening, Top-K schedules, transposition table, Expert integration, and tests.
6. **Analytics and portfolio polish:** logging, reproducible tournaments, UI heatmap/metrics, README, reports, and end-to-end verification.

Each phase ends with focused tests, the full test suite, a review of its diff, and a logical local commit. No remote is configured or pushed.

## 15. Known Limitations

- Gomoku strength is bounded by Python search speed and conservative candidate limits.
- The heuristic recognizes explainable local patterns but is not a solved-game strategy.
- Background search uses a thread, so it improves responsiveness but not CPU parallelism.
- Time-based node totals can vary by machine; seeded non-time-limited evaluations remain reproducible.
- The release uses the simplified five-or-more rule and does not implement blocked-ends or forbidden-move variants.
- Pygame is a desktop interface; accessibility and touch input are outside this release.

## 16. Future Roadmap

Future work may investigate MCTS, reinforcement learning, neural policy/value networks, a web interface, and online multiplayer only after this search-based release is stable. None of those features are implementation requirements for this release.
