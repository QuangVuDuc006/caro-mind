# CaroMind v1.0 Stabilization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a stable, tested, packageable CaroMind AI v1.0 from the current responsive-redesign worktree.

**Architecture:** Preserve the existing game/search boundaries and single-worker coordinator. Fix lifecycle correctness first, then extract pure/controller boundaries with compatibility re-exports, optimize the renderer from measured evidence, harden schema validation, and add automated release gates.

**Tech Stack:** Python 3.11+, Pygame 2.5+, Pytest 8.x, Ruff, pytest-cov, mypy, setuptools/build, GitHub Actions

## Global Constraints

- Do not change freestyle five-or-more rules or `(row, column)` ordering.
- Preserve every current desktop mode, setup control, heatmap, analytics view, undo, pause, restart, and responsive layout.
- Do not push, force-push, rewrite history, clean, reset, or discard pre-existing worktree changes.
- Use deterministic synchronization in concurrency tests; do not add long sleeps.
- Use standard-library validation and atomic file operations rather than a large new runtime dependency.
- Keep the external JSON match-record shape at schema version 1.
- Retain compatibility imports while moving public classes/functions.
- Every production behavior change follows a failing-test-first cycle.

---

### Task 1: AI lifecycle and pending-control release blockers

**Files:**
- Modify: `ui/pygame_app.py`
- Modify: `ui/ai_coordinator.py`
- Modify: `ai/random_agent.py`
- Modify: `ai/expert_agent.py`
- Test: `tests/test_pygame_smoke.py`
- Test: `tests/test_game_modes.py`
- Test: `tests/test_ai_coordinator.py`
- Test: `tests/test_agents.py`
- Test: `tests/test_expert_agent.py`

**Interfaces:**
- Preserve: `AICoordinator.submit/poll/invalidate/is_current/close`.
- Produce: controller-owned result acceptance, closed-state no-ops, position-derived seeded Easy selection, and cancellation-clean Expert cache state.

- [ ] Add a Pygame test that schedules a blocking AI after one human move, renders, and expects mode/size/difficulty/undo controls to remain enabled. Run it and confirm failure because `coordinator.pending` disables the controls.
- [ ] Add deterministic controller tests for pending Undo, Restart, mode/size/difficulty changes, repeated Undo, completion-before-invalidation, stale result discard, externally submitted generation rejection, and post-close no-op behavior. Run them and confirm only missing contracts fail.
- [ ] Add a QUIT test using an agent entry `Event`; process one quit event and assert the worker is never entered.
- [ ] Add seeded Easy tests that compare identical positions after discard/restart with a fresh same-seed agent. Add an Expert cancellation test that verifies table/root state is cleared. Verify both fail on the existing mutable-state behavior.
- [ ] Remove only the pending-state UI gates. Require a polled result to match `pending_generation` before consuming it, gate update/schedule on `_closed`, and leave the run loop before update/render after QUIT.
- [ ] Derive Easy selection from a stable hash of base seed, board key, player, and legal move list. Clear Expert table state after a request-local cancellation is observed.
- [ ] Run focused tests, then the full suite.

### Task 2: Semantic controller issues and controller/factory extraction

**Files:**
- Create: `ai/factory.py`
- Create: `ui/game_controller.py`
- Modify: `analytics/evaluation.py`
- Modify: `ui/pygame_app.py`
- Test: `tests/test_agents.py`
- Test: `tests/test_game_modes.py`
- Test: `tests/test_pygame_smoke.py`
- Test: `tests/test_packaging.py`

**Interfaces:**
- Produce: `ai.factory.create_agent(spec: str, *, seed: int | None = None)`.
- Produce: `ControllerIssue(kind: IssueKind, message: str, retryable: bool)` and `GameController` from `ui.game_controller`.
- Preserve: `from analytics.evaluation import create_agent` and `from ui.pygame_app import GameController` compatibility.

- [ ] Add failing tests proving a worker error enables Retry AI while a match-log failure does not and cannot be cleared through `toggle_pause()`.
- [ ] Add a subprocess import test proving `ui.game_controller` loads without importing Pygame.
- [ ] Move the factory to `ai/factory.py`; re-export it from evaluation.
- [ ] Move controller/protocol/setup validation to `ui/game_controller.py`; use a typed issue and re-export `GameController` from `ui/pygame_app.py`.
- [ ] Update imports without changing controller behavior; run controller/CLI/packaging tests and the full suite.

### Task 3: Pure presentation, layout, and control-state extraction

**Files:**
- Create: `ui/presentation.py`
- Create: `ui/app_layout.py`
- Create: `ui/control_panel.py`
- Modify: `ui/pygame_app.py`
- Modify: `ui/components.py`
- Test: `tests/test_presentation.py`
- Test: `tests/test_app_layout.py`
- Test: `tests/test_control_panel.py`
- Test: `tests/test_pygame_smoke.py`

**Interfaces:**
- Produce: immutable `StatusView`, `AnalysisView`, `AppLayout`, `ControlViewState`, and `ControlAction` values.
- Preserve forwarding properties such as `mode_button`, `panel_rect`, and `analytics_rect` during migration.

- [ ] Write failing pure tests for the status matrix, analytics ordering/formatting, wide/narrow/expanded layout containment, and hidden-control focus traversal after desktop-to-narrow resize.
- [ ] Extract pure presentation derivation and eliminate exact-message checks such as `status_message == "Match restarted"`.
- [ ] Extract deterministic layout calculation using rectangle tuples plus `BoardGeometry`.
- [ ] Move control ownership, focus navigation, hit testing, labels, and enabled-state calculation into `ControlPanel`; keep action execution in `PygameApp`.
- [ ] Run pure tests, Pygame smoke tests, and the full suite. Keep extracting only while behavior remains green.

### Task 4: Renderer allocation optimization and benchmark

**Files:**
- Modify: `ui/board_renderer.py`
- Create: `analytics/render_benchmark.py`
- Test: `tests/test_pygame_smoke.py`
- Test: `tests/test_render_benchmark.py`
- Modify: `README.md`
- Create: `reports/render_benchmark.json`

**Interfaces:**
- Produce: reusable board-sized scratch overlay keyed by board pixel dimensions.
- Produce: `python -m analytics.render_benchmark --frames N --output PATH` with strict JSON output.

- [ ] Add a failing allocation test: after warm-up, moved/heatmap/hover rendering allocates no window-sized alpha surfaces; resizing allocates exactly one replacement board-sized scratch surface.
- [ ] Add pixel tests for transparent clearing, out-of-range heatmap entries, resize cache recreation, and no stale pixels.
- [ ] Implement one reusable board-local scratch surface and coordinate translation without changing paint order.
- [ ] Add a deterministic benchmark that reports environment, frames, p50/p95 milliseconds, and explicit surface allocations for idle/heatmap/hover paths.
- [ ] Capture after numbers on the same SDL dummy configuration and document both baseline and optimized results without extrapolating to native GPU performance.

### Task 5: Analytics schema and atomic persistence

**Files:**
- Modify: `analytics/models.py`
- Modify: `analytics/match_logger.py`
- Modify: `analytics/evaluation.py`
- Modify: `analytics/benchmark.py`
- Test: `tests/test_match_logger.py`
- Test: `tests/test_evaluation.py`
- Test: `tests/test_benchmark.py`

**Interfaces:**
- Preserve: `MatchRecord.to_dict()` schema version 1 output.
- Produce: strict `PlayerKind`/terminal-result validation and atomic report writing.

- [ ] Add failing tests for unknown/empty player kind, invalid UUID, board size below five, unknown/nonterminal result, duplicate move, invalid alternation, move after terminal state, and result/replay mismatch.
- [ ] Replay coordinate moves through `GameState`, reject illegal histories, and compare the derived terminal result with the record result. Validate UUID syntax while retaining string serialization.
- [ ] Add fail-before-replace tests for report writers and implement same-directory temporary write, flush/fsync, and `os.replace` cleanup.
- [ ] Preserve serialize-before-open JSONL behavior and run analytics tests plus the full suite.

### Task 6: Repository hygiene, CI, coverage, and incremental typing

**Files:**
- Modify: `pyproject.toml`
- Modify: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `.editorconfig`
- Create: `.gitattributes`
- Create: `.github/workflows/ci.yml`
- Modify: `.gitignore`
- Modify: formatted Python files reported by `ruff format --check`

**Interfaces:**
- Produce: reproducible commands `ruff check .`, `ruff format --check .`, `python -m pytest --cov`, `mypy`, and `python -m build`.

- [ ] Configure Ruff target Python 3.11 and a stable line length; add LF/CRLF rules without forcing unrelated binary changes.
- [ ] Split runtime and dev dependencies; include Pytest, pytest-cov, Ruff, mypy, and build in dev setup.
- [ ] Apply Ruff formatting once and keep formatting-only changes isolated from later logic commits where Git history permits.
- [ ] Install dev tools, measure coverage, and set `fail_under` no higher than the measured integer baseline.
- [ ] Enable mypy incrementally for `game`, analytics models, AI models/interfaces, and extracted controller/presentation modules; fix real errors rather than blanket-ignore them.
- [ ] Add Windows/Ubuntu and Python 3.11/3.12 CI jobs for lint/format/diff, compile, coverage tests, mypy, and package build.

### Task 7: Packaging and release documentation

**Files:**
- Modify: `pyproject.toml`
- Modify: `main.py`
- Modify: `README.md`
- Modify: `tests/test_packaging.py`
- Modify: `tests/test_artifacts.py`
- Modify: `scripts/capture_demo.py`
- Modify: `assets/demo.png`

**Interfaces:**
- Produce: `caromind` console entry point and wheel/sdist artifacts.

- [ ] Add tests asserting package metadata, console entry point, and runtime/dev dependency separation.
- [ ] Build wheel/sdist, install the wheel into a fresh temporary virtual environment, run CLI help outside the repository CWD, and perform a headless one-frame smoke import.
- [ ] Make default runtime data paths independent of repository CWD or document/configure a writable per-user location with test injection.
- [ ] Update README with architecture, lifecycle/cancellation, test/coverage/type/build commands, renderer benchmark, release checklist, and verified limitations.
- [ ] Regenerate deterministic screenshot/report artifacts only when their producing code changed; verify dimensions/schema and inspect the image.

### Task 8: Minimum deterministic AI release gates

**Files:**
- Create: `analytics/tactical_fixtures.py`
- Create: `tests/test_tactical_fixtures.py`
- Modify: `analytics/benchmark.py`
- Modify: `README.md`

**Interfaces:**
- Produce: versioned fixture records with legal move sequence, side to move, accepted move set, and scenario tag.

- [ ] Add legal deterministic fixtures for win-in-one, both-end block-in-one, edge/diagonal threat, open-four preference, fork creation/prevention, and forced-loss delay.
- [ ] Assert fixture replay legality and no early terminal state.
- [ ] Gate Medium and no-deadline Hard/Expert on accepted move sets; retain Minimax/Alpha-Beta parity as a consistency check, not strength evidence.
- [ ] Separate cap-terminated evaluation games from true board draws in report data without mislabelling historical schema values.
- [ ] Document the larger paired tournament matrix, Elo/confidence reporting, and 15x15/20x20 live timing as post-v1 work.

### Task 9: Final review, verification, and commits

**Files:**
- Review all changed source, tests, config, docs, and artifacts.

- [ ] Request final architecture/correctness/security review over the complete branch diff and fix every Critical/Important issue.
- [ ] Run `python -m compileall .`, `ruff check .`, `ruff format --check .`, `python -m pytest`, coverage, mypy, package build/install smoke, `git diff --check`, and `git status --short`.
- [ ] Re-run explicit pending Undo/Restart/setup/QUIT, no-stale/no-double-move, resize alignment, heatmap freshness, invalid analytics, and asset/package checks.
- [ ] Create local commits by logical concern, staging explicit paths only. Do not push or tag.
