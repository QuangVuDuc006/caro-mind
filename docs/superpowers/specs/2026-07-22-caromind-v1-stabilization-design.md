# CaroMind v1.0 Stabilization Design

## Goal

Turn the current responsive-redesign worktree into a stable, packageable,
portfolio-ready v1.0 without changing the freestyle rules or weakening the
existing deterministic search contracts.

## Assumptions

- The existing uncommitted interface redesign is intended product work and is
  preserved.
- The desktop release supports the four bundled agents. Third-party agents
  remain an extension point, but a non-cooperative callable cannot be forcibly
  stopped safely inside a Python thread and remains a documented limitation.
- Python 3.11 and 3.12 on Windows and Ubuntu are the release CI targets.
- The attached stabilization brief is the approved design direction; no
  additional approval checkpoint is required.

## Findings that change the release plan

1. Pending AI work is already generation-safe at the controller boundary, but
   the redesigned UI disables Undo and setup controls, making the safe paths
   unreachable.
2. Result acceptance checks coordinator currency but not whether the result
   belongs to the controller's recorded pending generation.
3. A QUIT event can still run one update and schedule fresh AI work before the
   loop exits.
4. Seeded Easy and Expert keep mutable state across discarded generations.
   Discarded work can therefore affect a later request even though its move is
   correctly rejected.
5. Persistence failures and AI failures share one string field, causing a log
   error to expose a misleading Retry AI action.
6. `GameController` is display-independent in behavior but lives in the
   Pygame module and imports its agent factory from an analytics CLI module.
7. The renderer allocates up to three 1180 x 760 alpha surfaces per active
   frame. The measured worst path allocates about 10.26 MiB per frame and has a
   7.949 ms p95 renderer time under SDL's dummy driver.
8. Match records validate primitive values but not UUID syntax, player kinds,
   terminal results, alternating turns, duplicate cells, or result/replay
   consistency.
9. The repository has no CI, coverage gate, incremental type checking, or
   stable line-ending/format configuration.

## Architecture

The refactor is incremental and keeps inheritance for v1:

```text
main.py / scripts.capture_demo
              |
        ui.pygame_app
          |-- ui.game_controller --> ui.ai_coordinator --> bundled agents
          |                         --> ai.factory
          |-- ui.presentation ------> immutable game/AI models
          |-- ui.app_layout --------> BoardGeometry and rectangle tuples
          |-- ui.control_panel -----> Pygame controls and focus policy
          |-- ui.panel_renderer ----> presentation/control view models
          `-- ui.board_renderer ----> immutable snapshot and board geometry
```

`AICoordinator` continues to own the single worker, private state copy,
generation counter, cancellation event, structured worker errors, and
shutdown. `GameController` owns scheduling policy, controller request
ownership, validation, state transitions, aggregate match metrics, and typed
issues. No event bus or generic service layer is introduced.

## AI lifecycle contract

```text
human/action event
  -> invalidate controller-owned generation with a reason
  -> signal cooperative cancellation
  -> mutate/rebuild state or setup
  -> discard any result not matching both coordinator generation and
     controller pending generation
```

Undo, restart, mode, board size, difficulty, and window close remain available
while AI is pending. QUIT exits the frame loop before update/render. Scheduling
and update are closed-state no-ops.

Seeded Easy selection becomes position-derived rather than stream-derived so
discarded requests cannot consume future randomness. Expert clears partial
table state when a cooperative cancellation is observed.

## Error model

Controller issues are semantic values, not presentation strings. AI issues are
retryable. Persistence issues are visible but never enable Retry AI and are not
cleared by an AI retry action. Presentation maps issue kind and controller
state to text/tone.

## Renderer design

`BoardRenderer` owns one reusable board-sized `SRCALPHA` scratch surface.
Heatmap, last/winning state, and hover draw sequentially into the cleared
scratch surface using board-local coordinates, then blit it at the board
origin. The cache is recreated only when the board pixel size changes. Pixel
order remains heatmap, state, grid, winning line, hover, stones.

The release benchmark records environment, board/window size, frames, p50/p95,
and explicit surface allocations for idle, heatmap, and heatmap-plus-hover.
Native-driver numbers are informational; deterministic allocation assertions
are the automated performance gate.

## Analytics contract

Schema version remains 1 and the JSON shape remains backward compatible.
Construction rejects unknown player kinds, nonterminal/unknown results,
invalid UUIDs, invalid board sizes, repeated coordinates, non-alternating
replays, moves after a terminal state, and result/replayed-board mismatches.
No Pydantic dependency is added.

Match-log writes retain serialize-before-open behavior. Report writers use a
same-directory temporary file plus atomic replace. A future schema reader or
migration layer is deferred until the project actually consumes old JSONL
records.

## Quality and release gates

- Ruff lint and format checks are configured in `pyproject.toml`.
- LF is normalized for source/docs/config while Windows command scripts keep
  CRLF.
- GitHub Actions runs lint, compile, coverage tests, and packaging smoke on
  Ubuntu/Windows with Python 3.11/3.12.
- Coverage threshold is set only after measuring the real baseline.
- Mypy is enabled incrementally for pure domain/model/controller modules.
- A wheel and sdist are built; the wheel is installed in a fresh environment;
  CLI help and one headless render smoke path must succeed outside the repo
  working directory.

## Deferred after v1

- Per-attempt AI lifecycle JSONL telemetry and retention policy.
- Large 20-30 position tactical corpus, Elo, confidence intervals, and the
  full paired tournament matrix.
- Process isolation for untrusted/non-cooperative third-party agents.
- MCTS, reinforcement learning, and neural policy/value networks.
