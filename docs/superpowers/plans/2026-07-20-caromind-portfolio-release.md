# CaroMind AI Portfolio Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a portfolio-ready desktop Gomoku game with four explainable AI levels, responsive Pygame play, deterministic evaluation, benchmarks, logging, documentation, and at least 30–50 meaningful automated tests.

**Architecture:** Keep the deterministic game engine independent of AI and Pygame. AI searches private mutable state copies with make/undo, returns immutable decision records, and runs behind a one-worker UI coordinator. Analytics consumes public game/AI interfaces and provides JSONL logging plus seeded evaluation and benchmark commands.

**Tech Stack:** Python 3.11+, Pygame 2.5+, Pytest 8+, standard-library dataclasses, enum, argparse, concurrent.futures, json, random, and time.

## Global Constraints

- `CaroMind_AI_Roadmap.md` and the approved design specification remain preserved.
- The default board is exactly 15×15 and size 20 is supported through configuration and UI setup.
- Five or more contiguous stones wins; blocked-end and forbidden-move rules are excluded.
- Internal cells are `EMPTY = 0`, `PLAYER_X = 1`, and `PLAYER_O = -1`.
- Game and AI modules must not import Pygame.
- Search uses private copies plus make/undo; it never mutates live UI state.
- Easy randomness and all evaluation runs are seedable.
- NumPy is not added unless measured final benchmarks demonstrate a clear need.
- MCTS, reinforcement learning, neural networks, web, and online multiplayer remain documentation-only future work.
- Each implementation task follows red-green-refactor and ends with focused tests, the full suite, diff review, and a local commit.
- No remote repository is configured or pushed.

---

## File Map

```text
pyproject.toml                         package metadata, dependencies, pytest settings
requirements.txt                      simple runtime/development installation list
config.py                             immutable app and AI defaults
main.py                               Pygame entry point
game/constants.py                     cell values and opponent helper
game/errors.py                        domain exception types
game/move.py                          immutable Move value
game/board.py                         mutable board and move stack
game/rules.py                         localized win and draw rules
game/game_state.py                    turns, result, modes, snapshots, lifecycle
game/terminal.py                      minimal headless Human-vs-Human runner
ai/models.py                          CandidateScore, SearchMetrics, AIDecision
ai/base_agent.py                      BaseAgent protocol/ABC
ai/move_generator.py                  nearby deterministic candidates
ai/evaluator.py                       explainable patterns and board/move scores
ai/random_agent.py                    Easy agent
ai/heuristic_agent.py                 Medium agent
ai/transposition_table.py             bounded depth-aware search cache
ai/minimax_agent.py                   plain Minimax and Alpha-Beta search
ai/expert_agent.py                    iterative-deepening Expert wrapper
analytics/models.py                   match and evaluation records
analytics/match_logger.py             UTF-8 JSONL logger
analytics/evaluation.py               seeded alternating-side tournaments
analytics/benchmark.py                fixed-position search comparison
ui/layout.py                          pure responsive geometry
ui/theme.py                           palette and typography constants
ui/heatmap.py                         pure score normalization and colors
ui/board_renderer.py                  board, stones, highlight, heatmap
ui/components.py                      buttons, selectors, analytics panel
ui/ai_coordinator.py                  one-worker generation-safe search
ui/pygame_app.py                      event loop and game-mode orchestration
tests/                                unit and integration coverage by package
assets/demo.png                       generated headless application screenshot
reports/benchmark.json                committed reproducible benchmark sample
reports/evaluation.json               committed seeded evaluation sample
README.md                             complete portfolio documentation
```

### Task 1: Project Foundation, Board, Move, and Rules

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `config.py`
- Create: `game/__init__.py`
- Create: `game/constants.py`
- Create: `game/errors.py`
- Create: `game/move.py`
- Create: `game/board.py`
- Create: `game/rules.py`
- Create: `tests/test_board.py`
- Create: `tests/test_rules.py`

**Interfaces:**
- Produces: `Move(row: int, col: int, player: int)` and `Move.position -> tuple[int, int]`.
- Produces: `Board(size: int = 15)`, `Board.make_move(row, col, player) -> Move`, `Board.undo_move() -> Move`, `Board.copy() -> Board`, `Board.key() -> tuple[tuple[int, ...], ...]`.
- Produces: `check_win_from(board, row, col) -> bool` and `is_draw(board) -> bool`.

- [ ] **Step 1: Add packaging and dependency metadata**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "caromind-ai"
version = "1.0.0"
requires-python = ">=3.11"
dependencies = ["pygame>=2.5,<3"]

[project.optional-dependencies]
dev = ["pytest>=8,<9"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
```

`requirements.txt` contains exact compatible floors:

```text
pygame>=2.5,<3
pytest>=8,<9
```

- [ ] **Step 2: Write failing Board tests**

```python
import pytest

from game.board import Board
from game.constants import EMPTY, PLAYER_O, PLAYER_X
from game.errors import CellOccupiedError, InvalidMoveError


def test_board_defaults_to_fifteen():
    board = Board()
    assert board.size == 15
    assert board.occupied_count == 0
    assert all(cell == EMPTY for row in board.cells for cell in row)


def test_board_supports_twenty():
    assert Board(20).size == 20


def test_make_and_undo_restore_board():
    board = Board(15)
    move = board.make_move(4, 7, PLAYER_X)
    assert move.position == (4, 7)
    assert board.cells[4][7] == PLAYER_X
    assert board.undo_move() == move
    assert board.cells[4][7] == EMPTY


def test_rejects_occupied_and_out_of_bounds_moves():
    board = Board(15)
    board.make_move(0, 0, PLAYER_X)
    with pytest.raises(CellOccupiedError):
        board.make_move(0, 0, PLAYER_O)
    with pytest.raises(InvalidMoveError):
        board.make_move(-1, 0, PLAYER_O)


def test_copy_and_key_are_independent():
    board = Board(15)
    board.make_move(7, 7, PLAYER_X)
    clone = board.copy()
    clone.make_move(7, 8, PLAYER_O)
    assert board.cells[7][8] == EMPTY
    assert clone.key() != board.key()
```

- [ ] **Step 3: Run Board tests and verify collection fails**

Run: `python -m pytest tests/test_board.py -q`

Expected: FAIL during import because the `game` implementation does not exist.

- [ ] **Step 4: Implement constants, errors, Move, and Board minimally**

```python
EMPTY = 0
PLAYER_X = 1
PLAYER_O = -1
PLAYERS = (PLAYER_X, PLAYER_O)


def opponent(player: int) -> int:
    if player not in PLAYERS:
        raise ValueError(f"Unknown player: {player}")
    return -player
```

```python
@dataclass(frozen=True, slots=True)
class Move:
    row: int
    col: int
    player: int

    @property
    def position(self) -> tuple[int, int]:
        return self.row, self.col
```

`Board` validates sizes of at least five, owns `_cells`, `_moves`, and `_occupied_count`, returns read-only-by-convention cell rows through `cells`, validates player/bounds/occupancy, and makes `copy()` duplicate both grid and history.

- [ ] **Step 5: Run Board tests and verify they pass**

Run: `python -m pytest tests/test_board.py -q`

Expected: 5 passed.

- [ ] **Step 6: Write failing localized rule tests**

```python
import pytest

from game.board import Board
from game.constants import PLAYER_O, PLAYER_X
from game.rules import check_win_from, is_draw


@pytest.mark.parametrize("start,delta", [
    ((3, 2), (0, 1)),
    ((2, 3), (1, 0)),
    ((2, 2), (1, 1)),
    ((2, 8), (1, -1)),
])
def test_detects_five_in_every_axis(start, delta):
    board = Board(15)
    for index in range(5):
        row = start[0] + delta[0] * index
        col = start[1] + delta[1] * index
        board.make_move(row, col, PLAYER_X)
    assert check_win_from(board, row, col)


def test_six_contiguous_stones_also_win():
    board = Board(15)
    for col in range(6):
        board.make_move(4, col, PLAYER_O)
    assert check_win_from(board, 4, 2)


def test_broken_and_short_lines_do_not_win():
    board = Board(15)
    for col in (1, 2, 4, 5, 6):
        board.make_move(5, col, PLAYER_X)
    assert not check_win_from(board, 5, 6)


def test_full_non_winning_board_is_draw():
    board = Board(5)
    pattern = (
        (1, 1, -1, 1, -1),
        (-1, -1, 1, -1, 1),
        (1, 1, -1, 1, -1),
        (-1, -1, 1, -1, 1),
        (1, -1, 1, -1, 1),
    )
    for row in range(5):
        for col in range(5):
            board.make_move(row, col, pattern[row][col])
    assert is_draw(board)
```

- [ ] **Step 7: Run rule tests and verify they fail**

Run: `python -m pytest tests/test_rules.py -q`

Expected: FAIL because `game.rules` is absent.

- [ ] **Step 8: Implement four-axis localized win and draw detection**

```python
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def check_win_from(board: Board, row: int, col: int, win_length: int = 5) -> bool:
    if not board.in_bounds(row, col):
        return False
    player = board.cells[row][col]
    if player == EMPTY:
        return False
    for row_step, col_step in DIRECTIONS:
        count = 1
        count += _count(board, row, col, row_step, col_step, player)
        count += _count(board, row, col, -row_step, -col_step, player)
        if count >= win_length:
            return True
    return False


def is_draw(board: Board) -> bool:
    return board.occupied_count == board.size * board.size
```

- [ ] **Step 9: Verify Task 1 and commit**

Run: `python -m pytest tests/test_board.py tests/test_rules.py -q`

Expected: at least 12 passed including parameterized cases.

Run: `git diff --check`

Expected: no output.

Commit:

```bash
git add pyproject.toml requirements.txt config.py game tests/test_board.py tests/test_rules.py
git commit -m "feat: build core board and rules"
```

### Task 2: GameState, Lifecycle, and Terminal Play

**Files:**
- Create: `game/game_state.py`
- Create: `game/terminal.py`
- Create: `tests/test_game_state.py`
- Create: `tests/test_terminal.py`

**Interfaces:**
- Consumes: `Board`, `Move`, `check_win_from`, `is_draw`, and player constants.
- Produces: `GameMode`, `GameResult`, frozen `GameSnapshot`, and `GameState` lifecycle methods.
- Produces: `python -m game.terminal --size 15` headless local play.

- [ ] **Step 1: Write failing GameState tests**

```python
import pytest

from game.constants import PLAYER_O, PLAYER_X
from game.errors import GameFinishedError, WrongTurnError
from game.game_state import GameMode, GameResult, GameState


def test_x_starts_and_turns_alternate():
    state = GameState(size=15, mode=GameMode.HUMAN_VS_HUMAN)
    state.make_move(7, 7)
    assert state.current_player == PLAYER_O
    state.make_move(7, 8)
    assert state.current_player == PLAYER_X


def test_wrong_explicit_player_is_rejected():
    state = GameState()
    with pytest.raises(WrongTurnError):
        state.make_move(7, 7, PLAYER_O)


def test_win_locks_game_until_undo_or_restart():
    state = GameState()
    for col in range(4):
        state.make_move(3, col)
        state.make_move(4, col)
    state.make_move(3, 4)
    assert state.result == GameResult.X_WINS
    with pytest.raises(GameFinishedError):
        state.make_move(5, 5)
    state.undo_move()
    assert state.result == GameResult.IN_PROGRESS


def test_restart_and_snapshot_are_independent():
    state = GameState(size=20, mode=GameMode.HUMAN_VS_AI)
    state.make_move(10, 10)
    snapshot = state.snapshot()
    state.restart()
    assert snapshot.cells[10][10] == PLAYER_X
    assert state.board.occupied_count == 0
    assert state.board.size == 20
    assert state.mode == GameMode.HUMAN_VS_AI
```

- [ ] **Step 2: Run state tests and verify they fail**

Run: `python -m pytest tests/test_game_state.py -q`

Expected: FAIL because lifecycle types are absent.

- [ ] **Step 3: Implement modes, results, snapshots, and lifecycle**

```python
class GameMode(str, Enum):
    HUMAN_VS_HUMAN = "human_vs_human"
    HUMAN_VS_AI = "human_vs_ai"
    AI_VS_AI = "ai_vs_ai"


class GameResult(str, Enum):
    IN_PROGRESS = "in_progress"
    X_WINS = "x_wins"
    O_WINS = "o_wins"
    DRAW = "draw"


@dataclass(frozen=True, slots=True)
class GameSnapshot:
    size: int
    cells: tuple[tuple[int, ...], ...]
    current_player: int
    result: GameResult
    mode: GameMode
    moves: tuple[Move, ...]
```

`GameState.make_move` delegates board validation, computes win before draw, changes the player only for an in-progress result, and preserves the winning player as current on terminal positions. `undo_move` recomputes an in-progress state because only the latest applied move can have produced the current terminal state. `restart` reconstructs a same-sized board without changing the mode.

- [ ] **Step 4: Add terminal rendering and parsing tests**

```python
from game.game_state import GameState
from game.terminal import parse_position, render_board


def test_parse_position_uses_one_based_input():
    assert parse_position("8 9", size=15) == (7, 8)


def test_render_board_contains_stones():
    state = GameState(size=5)
    state.make_move(2, 2)
    rendered = render_board(state.snapshot())
    assert "X" in rendered
    assert "1 2 3 4 5" in rendered
```

- [ ] **Step 5: Implement terminal entry point**

`parse_position` validates two one-based integers, `render_board` labels rows and columns, and `main` supports move input plus `undo`, `restart`, and `quit` without importing Pygame.

- [ ] **Step 6: Verify Phase 1 and commit**

Run: `python -m pytest tests/test_board.py tests/test_rules.py tests/test_game_state.py tests/test_terminal.py -q`

Expected: at least 24 passed.

Run: `python -m game.terminal --help`

Expected: usage text containing `--size`.

Commit:

```bash
git add game tests config.py
git commit -m "feat: complete phase one game engine"
```

### Task 3: Pure UI Geometry and Pygame Human Play

**Files:**
- Create: `ui/__init__.py`
- Create: `ui/theme.py`
- Create: `ui/layout.py`
- Create: `ui/heatmap.py`
- Create: `ui/board_renderer.py`
- Create: `ui/components.py`
- Create: `ui/pygame_app.py`
- Create: `main.py`
- Create: `tests/test_ui_layout.py`
- Create: `tests/test_heatmap.py`
- Create: `tests/test_pygame_smoke.py`

**Interfaces:**
- Consumes: frozen `GameSnapshot` and GameState lifecycle.
- Produces: `BoardGeometry`, `score_intensity`, `heat_color`, `BoardRenderer`, `Button`, and `PygameApp`.

- [ ] **Step 1: Write failing pure geometry and heatmap tests**

```python
from ui.heatmap import normalize_scores
from ui.layout import BoardGeometry


def test_board_geometry_round_trips_cells():
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=15)
    center = geometry.cell_center(7, 9)
    assert geometry.cell_at(*center) == (7, 9)


def test_board_geometry_rejects_panel_click():
    geometry = BoardGeometry(left=20, top=20, pixels=600, size=20)
    assert geometry.cell_at(700, 300) is None


def test_heatmap_normalizes_negative_and_positive_scores():
    values = normalize_scores({(1, 1): -10, (2, 2): 0, (3, 3): 30})
    assert values[(1, 1)] == 0.0
    assert values[(3, 3)] == 1.0
    assert 0.0 < values[(2, 2)] < 1.0
```

- [ ] **Step 2: Implement display-independent geometry and heatmap functions**

```python
@dataclass(frozen=True, slots=True)
class BoardGeometry:
    left: int
    top: int
    pixels: int
    size: int

    @property
    def cell_size(self) -> float:
        return self.pixels / self.size

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        return (
            round(self.left + (col + 0.5) * self.cell_size),
            round(self.top + (row + 0.5) * self.cell_size),
        )
```

`normalize_scores` maps a constant set to `1.0` and otherwise performs min-max normalization; `heat_color` interpolates cool-to-warm RGBA values.

- [ ] **Step 3: Implement renderer, controls, and Human-vs-Human app**

`PygameApp` initializes Pygame only inside construction/run, processes QUIT and mouse events, derives geometry on resize, draws the setup/control panel, delegates legal clicks to `GameState`, and wires restart/undo. `main.py` parses `--size`, `--mode`, and `--seed` before launching.

- [ ] **Step 4: Add dummy-video smoke coverage**

```python
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from ui.pygame_app import PygameApp


def test_app_can_render_one_frame_and_close():
    app = PygameApp(size=15)
    app.render()
    assert pygame.display.get_surface() is not None
    app.close()
```

- [ ] **Step 5: Verify Phase 2 and commit**

Run: `python -m pytest tests/test_ui_layout.py tests/test_heatmap.py tests/test_pygame_smoke.py -q`

Expected: all tests pass under the dummy video driver.

Run: `python -m pytest -q`

Expected: all Phase 1–2 tests pass.

Commit:

```bash
git add main.py ui tests config.py
git commit -m "feat: add responsive pygame human play"
```

### Task 4: AI Decision Models and Candidate Generation

**Files:**
- Create: `ai/__init__.py`
- Create: `ai/models.py`
- Create: `ai/base_agent.py`
- Create: `ai/move_generator.py`
- Create: `tests/test_move_generator.py`

**Interfaces:**
- Consumes: `GameState`, `Move`, and player constants.
- Produces: frozen `CandidateScore`, `SearchMetrics`, `AIDecision`.
- Produces: `generate_candidates(board, radius=1) -> list[tuple[int, int]]`.

- [ ] **Step 1: Write failing candidate tests**

```python
from ai.move_generator import generate_candidates
from game.board import Board
from game.constants import PLAYER_X


def test_empty_board_generates_center_only():
    assert generate_candidates(Board(15), radius=1) == [(7, 7)]


def test_candidates_are_empty_in_bounds_unique_and_sorted():
    board = Board(15)
    board.make_move(0, 0, PLAYER_X)
    moves = generate_candidates(board, radius=2)
    assert moves == sorted(set(moves))
    assert (0, 0) not in moves
    assert all(0 <= row < 15 and 0 <= col < 15 for row, col in moves)


def test_radius_one_excludes_distance_two():
    board = Board(15)
    board.make_move(7, 7, PLAYER_X)
    assert (9, 7) not in generate_candidates(board, radius=1)
    assert (9, 7) in generate_candidates(board, radius=2)
```

- [ ] **Step 2: Implement frozen decision records and agent interface**

```python
@dataclass(frozen=True, slots=True)
class CandidateScore:
    move: tuple[int, int]
    score: float


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    depth: int = 0
    nodes: int = 0
    prunes: int = 0
    table_hits: int = 0
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class AIDecision:
    move: tuple[int, int] | None
    evaluation: float
    candidates: tuple[CandidateScore, ...]
    metrics: SearchMetrics
    principal_variation: tuple[tuple[int, int], ...]
    agent_name: str
```

- [ ] **Step 3: Implement nearby candidate generation**

Iterate occupied cells, add every empty coordinate inside the clipped Chebyshev square, deduplicate with a set, and return sorted coordinates. If no candidates remain, return all legal empty cells so unusual test states remain playable.

- [ ] **Step 4: Verify and commit**

Run: `python -m pytest tests/test_move_generator.py -q`

Expected: all candidate tests pass.

Commit:

```bash
git add ai tests/test_move_generator.py
git commit -m "feat: add AI decisions and candidate generation"
```

### Task 5: Evaluator, Easy AI, and Medium AI

**Files:**
- Create: `ai/evaluator.py`
- Create: `ai/random_agent.py`
- Create: `ai/heuristic_agent.py`
- Create: `tests/test_evaluator.py`
- Create: `tests/test_agents.py`

**Interfaces:**
- Consumes: candidate generation and decision records.
- Produces: `evaluate_board`, `score_move`, `rank_moves`, `RandomAgent`, and `HeuristicAgent`.

- [ ] **Step 1: Write failing evaluator ordering tests**

```python
from ai.evaluator import evaluate_board, score_move
from game.board import Board
from game.constants import PLAYER_O, PLAYER_X


def line_board(length: int, open_left: bool = True) -> Board:
    board = Board(15)
    start = 4 if open_left else 0
    for col in range(start, start + length):
        board.make_move(7, col, PLAYER_X)
    return board


def test_five_scores_above_open_four():
    assert evaluate_board(line_board(5), PLAYER_X) > evaluate_board(line_board(4), PLAYER_X)


def test_open_four_scores_above_blocked_four():
    open_board = line_board(4)
    blocked = line_board(4, open_left=False)
    blocked.make_move(0, 4, PLAYER_O)
    assert evaluate_board(open_board, PLAYER_X) > evaluate_board(blocked, PLAYER_X)


def test_immediate_winning_move_has_terminal_priority():
    board = line_board(4)
    winning = score_move(board, (7, 8), PLAYER_X)
    quiet = score_move(board, (6, 8), PLAYER_X)
    assert winning > quiet
```

- [ ] **Step 2: Implement line extraction and explainable pattern scoring**

Scan maximal row, column, and diagonal lines once for board evaluation. Convert runs into `(length, open_ends)` patterns and score with configuration values. `score_move` temporarily makes/undos the player move for attack, repeats for the opponent defense threat, adds center/local-density values, and applies the configured defense weight.

- [ ] **Step 3: Write failing Easy and Medium behavior tests**

```python
from ai.heuristic_agent import HeuristicAgent
from ai.random_agent import RandomAgent
from game.game_state import GameState


def test_random_agent_is_seed_reproducible():
    state = GameState()
    state.make_move(7, 7)
    assert RandomAgent(seed=42).choose_move(state).move == RandomAgent(seed=42).choose_move(state).move


def test_heuristic_takes_immediate_win():
    state = tactical_state(ai_has_four=True)
    assert HeuristicAgent().choose_move(state).move == (7, 8)


def test_heuristic_blocks_immediate_loss():
    state = tactical_state(opponent_has_four=True)
    assert HeuristicAgent().choose_move(state).move == (7, 8)


def test_agents_return_none_for_terminal_state():
    state = won_state()
    assert RandomAgent(seed=1).choose_move(state).move is None
    assert HeuristicAgent().choose_move(state).move is None
```

Test helpers construct positions through legal alternating `GameState.make_move` calls so turn and terminal behavior are realistic.

- [ ] **Step 4: Implement Random and Heuristic decisions**

Easy uses its private `random.Random(seed)` over radius-one candidates. Medium ranks radius-two candidates, explicitly selects a winning move before a required block, then uses descending score and row-major ties. Both record root candidates, elapsed time, and zero-depth metrics.

- [ ] **Step 5: Verify Phases 3–4 and commit**

Run: `python -m pytest tests/test_evaluator.py tests/test_agents.py tests/test_move_generator.py -q`

Expected: all AI pipeline tests pass.

Run: `python -m pytest -q`

Expected: full suite passes.

Commit:

```bash
git add ai config.py tests
git commit -m "feat: add easy and medium AI agents"
```

### Task 6: Minimax, Alpha-Beta, Ordering, Deadlines, and Metrics

**Files:**
- Create: `ai/minimax_agent.py`
- Create: `tests/test_minimax.py`
- Create: `tests/test_search_metrics.py`

**Interfaces:**
- Consumes: evaluator, ordered candidates, decisions, and GameState copy/make/undo.
- Produces: `MinimaxAgent(depth, use_alpha_beta, radius, top_k, time_limit_seconds)`.

- [ ] **Step 1: Write failing tactical equivalence tests**

```python
from ai.minimax_agent import MinimaxAgent


def test_minimax_takes_win_and_blocks_loss():
    agent = MinimaxAgent(depth=2, use_alpha_beta=False, time_limit_seconds=None)
    assert agent.choose_move(winning_state()).move == (7, 8)
    assert agent.choose_move(blocking_state()).move == (7, 8)


def test_alpha_beta_matches_plain_minimax():
    state = comparison_state()
    plain = MinimaxAgent(depth=3, use_alpha_beta=False, time_limit_seconds=None)
    pruned = MinimaxAgent(depth=3, use_alpha_beta=True, time_limit_seconds=None)
    plain_decision = plain.choose_move(state)
    pruned_decision = pruned.choose_move(state)
    assert pruned_decision.move == plain_decision.move
    assert pruned_decision.evaluation == plain_decision.evaluation
    assert pruned_decision.metrics.nodes <= plain_decision.metrics.nodes


def test_search_does_not_mutate_input_state():
    state = comparison_state()
    before = state.snapshot()
    MinimaxAgent(depth=2).choose_move(state)
    assert state.snapshot() == before
```

- [ ] **Step 2: Implement shared recursive search with optional pruning**

Use one `_search` method whose maximizing flag derives from `state.current_player == root_player`. Every recursive move is wrapped in `try/finally` so `undo_move` always runs. Terminal evaluation is `WIN_SCORE - ply` for the root winner and `-WIN_SCORE + ply` for a loss. Equal values preserve the first deterministically ordered move.

- [ ] **Step 3: Add deadline and metric tests**

```python
def test_alpha_beta_records_real_prunes():
    decision = MinimaxAgent(depth=3, use_alpha_beta=True, time_limit_seconds=None).choose_move(comparison_state())
    assert decision.metrics.nodes > 0
    assert decision.metrics.prunes > 0
    assert decision.metrics.depth == 3


def test_deadline_returns_a_legal_fallback():
    state = busy_state()
    decision = MinimaxAgent(depth=5, time_limit_seconds=0.001).choose_move(state)
    assert decision.move in state.board.empty_positions()
    assert decision.metrics.elapsed_seconds < 0.5
```

- [ ] **Step 4: Implement ordered roots, bounded candidates, fallback, and principal variation**

Rank immediate wins, blocks, and heuristic moves before recursion. Retain root scores for the decision. Raise and catch a private `SearchTimeout` at frequent checks, returning the best completed root candidate or the precomputed first legal fallback. Record nodes on entry and prunes exactly when `beta <= alpha` stops remaining siblings.

- [ ] **Step 5: Verify Phases 5–6 and commit**

Run: `python -m pytest tests/test_minimax.py tests/test_search_metrics.py -q`

Expected: tactical, equivalence, mutation-safety, pruning, and deadline tests pass.

Run: `python -m pytest -q`

Expected: full suite passes.

Commit:

```bash
git add ai/minimax_agent.py tests/test_minimax.py tests/test_search_metrics.py config.py
git commit -m "feat: add minimax and alpha-beta search"
```

### Task 7: Transposition Table and Expert Iterative Deepening

**Files:**
- Create: `ai/transposition_table.py`
- Create: `ai/expert_agent.py`
- Create: `tests/test_transposition_table.py`
- Create: `tests/test_expert_agent.py`

**Interfaces:**
- Consumes: Minimax search hooks, immutable board keys, and metrics.
- Produces: `BoundType`, `TranspositionEntry`, `TranspositionTable(max_entries)`.
- Produces: `ExpertAgent(max_depth, time_limit_seconds, top_k_by_depth, table_size)`.

- [ ] **Step 1: Write failing cache tests**

```python
from ai.transposition_table import BoundType, TranspositionEntry, TranspositionTable


def test_table_keeps_deeper_entry():
    table = TranspositionTable(max_entries=10)
    key = (((0,),), 1)
    table.store(key, TranspositionEntry(depth=4, score=10, bound=BoundType.EXACT, best_move=(0, 0)))
    table.store(key, TranspositionEntry(depth=2, score=5, bound=BoundType.EXACT, best_move=None))
    assert table.get(key).depth == 4


def test_table_is_bounded():
    table = TranspositionTable(max_entries=2)
    for index in range(3):
        table.store((index,), TranspositionEntry(1, index, BoundType.EXACT, None))
    assert len(table) == 2
```

- [ ] **Step 2: Implement FIFO-bounded depth-aware table**

Use an insertion-ordered dict. Replace only same-or-deeper entries, refresh replaced keys, and evict the oldest key when the configured maximum is exceeded.

- [ ] **Step 3: Write failing Expert tests**

```python
from ai.expert_agent import ExpertAgent


def test_iterative_deepening_reports_completed_depth():
    decision = ExpertAgent(max_depth=3, time_limit_seconds=2.0).choose_move(comparison_state())
    assert 1 <= decision.metrics.depth <= 3
    assert decision.move is not None


def test_expert_honors_top_k_schedule():
    agent = ExpertAgent(max_depth=2, time_limit_seconds=2.0, top_k_by_depth={1: 4, 2: 6})
    decision = agent.choose_move(busy_state())
    assert len(decision.candidates) <= 6


def test_transposition_table_produces_hits_on_repeated_search():
    agent = ExpertAgent(max_depth=3, time_limit_seconds=3.0)
    state = comparison_state()
    agent.choose_move(state)
    second = agent.choose_move(state)
    assert second.metrics.table_hits > 0
```

- [ ] **Step 4: Integrate bound-aware cache lookup and iterative deepening**

At each depth from one through `max_depth`, run a complete root search under the shared absolute deadline. Publish a decision only when the entire depth completes. Seed ordering with the prior principal-variation move. Cache bounds use the original alpha/beta window, and cache hits update or return the correct window result. The configured Top-K schedule selects limits based on remaining depth.

- [ ] **Step 5: Verify Phase 7 and commit**

Run: `python -m pytest tests/test_transposition_table.py tests/test_expert_agent.py -q`

Expected: cache replacement, bounds, iterative completion, Top-K, and cache-hit tests pass.

Run: `python -m pytest -q`

Expected: full suite passes.

Commit:

```bash
git add ai config.py tests/test_transposition_table.py tests/test_expert_agent.py
git commit -m "feat: add expert iterative search"
```

### Task 8: Match Records and JSONL Logging

**Files:**
- Create: `analytics/__init__.py`
- Create: `analytics/models.py`
- Create: `analytics/match_logger.py`
- Create: `tests/test_match_logger.py`

**Interfaces:**
- Consumes: moves, results, and AI decisions.
- Produces: `PlayerDescriptor`, `MatchRecord`, `MatchRecord.to_dict()`, and `JsonlMatchLogger.append(record)`.

- [ ] **Step 1: Write failing serialization and append tests**

```python
import json

from analytics.match_logger import JsonlMatchLogger
from analytics.models import MatchRecord, PlayerDescriptor


def test_match_record_serializes_stable_schema():
    record = sample_record()
    payload = record.to_dict()
    assert payload["schema_version"] == 1
    assert payload["moves"] == [[7, 7], [7, 8]]
    assert payload["player_x"]["kind"] == "human"


def test_jsonl_logger_appends_utf8_records(tmp_path):
    path = tmp_path / "nested" / "matches.jsonl"
    logger = JsonlMatchLogger(path)
    logger.append(sample_record())
    logger.append(sample_record(game_id="second"))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["game_id"] == "second"
```

- [ ] **Step 2: Implement frozen records and JSONL logger**

Use timezone-aware ISO-8601 UTC strings, explicit schema version 1, JSON-compatible coordinate lists, aggregate node/time/depth fields, and `ensure_ascii=False`. Create only the specific parent directory of the configured log path.

- [ ] **Step 3: Verify and commit**

Run: `python -m pytest tests/test_match_logger.py -q`

Expected: record schema and append tests pass.

Commit:

```bash
git add analytics tests/test_match_logger.py
git commit -m "feat: add versioned match logging"
```

### Task 9: Reproducible AI Evaluation and Search Benchmarks

**Files:**
- Create: `analytics/evaluation.py`
- Create: `analytics/benchmark.py`
- Create: `tests/test_evaluation.py`
- Create: `tests/test_benchmark.py`

**Interfaces:**
- Consumes: agent factory, GameState, MatchRecord, MinimaxAgent, and ExpertAgent.
- Produces: `run_match`, `run_evaluation`, `EvaluationSummary`, `run_benchmarks`, and module CLIs.

- [ ] **Step 1: Write failing reproducibility tests**

```python
from analytics.evaluation import run_evaluation


def test_seeded_evaluation_is_reproducible():
    first = run_evaluation("easy", "medium", games=4, size=9, seed=123, move_cap=81)
    second = run_evaluation("easy", "medium", games=4, size=9, seed=123, move_cap=81)
    assert first.result_counts == second.result_counts
    assert first.move_sequences == second.move_sequences


def test_evaluation_alternates_sides():
    summary = run_evaluation("easy", "medium", games=4, size=9, seed=8, move_cap=20)
    assert [game.agent_a_player for game in summary.games] == [1, -1, 1, -1]
```

- [ ] **Step 2: Implement agent factory, match loop, summary, and CLI**

Derive each game seed as `seed + game_index * 1009`, alternate agent A between X and O, stop on terminal result or move cap, validate every returned move, and aggregate outcomes plus mean nodes/time/depth. CLI arguments are `--agent-a`, `--agent-b`, `--games`, `--size`, `--seed`, `--move-cap`, and `--output`.

- [ ] **Step 3: Write failing benchmark equivalence tests**

```python
from analytics.benchmark import benchmark_position, standard_positions


def test_alpha_beta_matches_minimax_and_visits_no_more_nodes():
    result = benchmark_position(standard_positions()[0], depth=3)
    assert result.minimax_move == result.alpha_beta_move
    assert result.minimax_score == result.alpha_beta_score
    assert result.alpha_beta_nodes <= result.minimax_nodes


def test_benchmark_json_has_reduction_metrics():
    result = benchmark_position(standard_positions()[1], depth=2)
    payload = result.to_dict()
    assert "node_reduction_percent" in payload
    assert payload["depth"] == 2
```

- [ ] **Step 4: Implement fixed tactical positions and benchmark CLI**

Create at least three legal positions: immediate attack, forced defense, and midgame branching. Run both algorithms with the same depth, radius, ordering, Top-K, and no deadline. Fail the command if move or evaluation differs. CLI accepts `--depth` and `--output` and emits JSON plus a readable comparison table.

- [ ] **Step 5: Verify analytics and commit**

Run: `python -m pytest tests/test_evaluation.py tests/test_benchmark.py -q`

Expected: deterministic tournament and search-equivalence tests pass.

Run: `python -m pytest -q`

Expected: full suite passes.

Commit:

```bash
git add analytics tests/test_evaluation.py tests/test_benchmark.py
git commit -m "feat: add reproducible evaluation and benchmarks"
```

### Task 10: Background AI Coordination and Complete Pygame Modes

**Files:**
- Create: `ui/ai_coordinator.py`
- Modify: `ui/pygame_app.py`
- Modify: `ui/components.py`
- Modify: `ui/board_renderer.py`
- Modify: `ui/theme.py`
- Modify: `config.py`
- Create: `tests/test_ai_coordinator.py`
- Create: `tests/test_game_modes.py`
- Expand: `tests/test_pygame_smoke.py`

**Interfaces:**
- Consumes: all agent types, `AIDecision`, snapshots, match logger, and game modes.
- Produces: `AIRequest(generation, state, agent)` and `AIResult(generation, decision, error)`.
- Produces: complete setup/play/results flow with heatmap and analytics panels.

- [ ] **Step 1: Write failing coordinator race tests**

```python
from ui.ai_coordinator import AICoordinator


def test_coordinator_returns_decision_with_generation():
    coordinator = AICoordinator()
    generation = coordinator.submit(state_with_opening(), instant_agent((7, 8)))
    result = wait_for_result(coordinator)
    assert result.generation == generation
    assert result.decision.move == (7, 8)
    coordinator.close()


def test_cancel_generation_makes_prior_result_stale():
    coordinator = AICoordinator()
    old = coordinator.submit(state_with_opening(), blocking_agent())
    coordinator.invalidate()
    result = wait_for_result(coordinator)
    assert result.generation == old
    assert not coordinator.is_current(result)
    coordinator.close()
```

- [ ] **Step 2: Implement one-worker generation-safe coordinator**

Use `ThreadPoolExecutor(max_workers=1, thread_name_prefix="caromind-ai")`, monotonically increasing generation integers, private `GameState.copy()` submissions, nonblocking `poll()`, `invalidate()` on undo/restart/setup change, and idempotent `close()`.

- [ ] **Step 3: Write mode orchestration tests against controller methods**

```python
def test_human_vs_ai_undo_removes_pair_when_available():
    controller = make_controller(mode=GameMode.HUMAN_VS_AI)
    controller.apply_human_move(7, 7)
    controller.apply_ai_decision(decision((7, 8)))
    controller.undo()
    assert controller.state.board.occupied_count == 0


def test_ai_vs_ai_advances_one_decision_at_a_time_and_can_pause():
    controller = make_controller(mode=GameMode.AI_VS_AI)
    controller.apply_ai_decision(decision((7, 7)))
    controller.toggle_pause()
    assert controller.state.board.occupied_count == 1
    assert controller.paused


def test_restart_discards_visible_decision_and_pending_generation():
    controller = populated_controller()
    previous_generation = controller.coordinator.generation
    controller.restart()
    assert controller.last_decision is None
    assert controller.coordinator.generation > previous_generation
```

- [ ] **Step 4: Complete all Pygame modes and AI visualization**

Add setup selectors for mode, board size, human side, and difficulty. During play, schedule AI only when the position is in progress, the correct side is controlled by AI, no request is pending, and AI-vs-AI is not paused. Normalize candidate scores into translucent cell overlays; show top five candidates, principal variation, depth, nodes, prunes, table hits, evaluation, selected move, and elapsed time. Log exactly once when a match reaches terminal state.

- [ ] **Step 5: Verify UI integration and commit**

Run: `python -m pytest tests/test_ai_coordinator.py tests/test_game_modes.py tests/test_pygame_smoke.py tests/test_ui_layout.py tests/test_heatmap.py -q`

Expected: background, stale-result, mode, layout, heatmap, and dummy-display tests pass.

Run: `python -m pytest -q`

Expected: full suite passes with at least 50 tests.

Commit:

```bash
git add ui main.py config.py tests
git commit -m "feat: integrate AI modes and decision visualization"
```

### Task 11: Portfolio Documentation, Generated Evidence, and Final Verification

**Files:**
- Create: `README.md`
- Create: `assets/.gitkeep`
- Create: `reports/.gitkeep`
- Create: `scripts/capture_demo.py`
- Create: `assets/demo.png` by running the capture script
- Create: `reports/benchmark.json` by running the benchmark command
- Create: `reports/evaluation.json` by running the evaluation command
- Create: `tests/test_cli.py`
- Modify: `CaroMind_AI_Roadmap.md` only to add a non-destructive implementation-status link if useful; otherwise leave byte-for-byte unchanged.

**Interfaces:**
- Consumes: final desktop, evaluation, benchmark, and headless-rendering entry points.
- Produces: complete run instructions and reproducible evidence artifacts.

- [ ] **Step 1: Add CLI help and import smoke tests**

```python
import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", ["main", "analytics.evaluation", "analytics.benchmark"])
def test_cli_help(module):
    completed = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 0
    assert "usage" in completed.stdout.lower()
```

- [ ] **Step 2: Write complete README**

Document project purpose, demo image, feature matrix, package architecture, rule variant, all four AI levels, heuristic table, search and cache design, installation in a virtual environment, `python main.py`, terminal mode, tests, evaluation command, benchmark command, logging path/schema, reproducibility guarantees, exact checked-in results, current limitations, and excluded future roadmap features.

- [ ] **Step 3: Add deterministic headless screenshot script**

`scripts/capture_demo.py` sets `SDL_VIDEODRIVER=dummy`, constructs a representative in-progress board and fixed `AIDecision`, renders the normal application surface at 1280×800, saves `assets/demo.png`, and closes Pygame. It uses only project code and Pygame.

- [ ] **Step 4: Generate benchmark, evaluation, and demo evidence**

Run: `python -m analytics.benchmark --depth 3 --output reports/benchmark.json`

Expected: exit 0; every comparison reports equal move/score and Alpha-Beta nodes no greater than plain Minimax.

Run: `python -m analytics.evaluation --agent-a easy --agent-b medium --games 20 --size 9 --seed 20260720 --move-cap 81 --output reports/evaluation.json`

Expected: exit 0; JSON records seed `20260720`, 20 games, and outcome totals summing to 20.

Run: `python scripts/capture_demo.py`

Expected: exit 0 and a nonempty `assets/demo.png`.

- [ ] **Step 5: Perform fresh verification-before-completion checks**

Run: `python -m pytest -q`

Expected: at least 50 tests pass with zero failures.

Run: `python -m analytics.benchmark --depth 3`

Expected: all fixed positions report matching Minimax/Alpha-Beta moves and evaluations, with exact node/prune results printed.

Run: `python -m analytics.evaluation --agent-a easy --agent-b medium --games 4 --size 9 --seed 20260720 --move-cap 81`

Expected: four completed games and deterministic result totals.

Run: `python -m compileall -q game ai analytics ui main.py config.py`

Expected: exit 0 and no output.

Run: `git diff --check`

Expected: no output.

Run: `git status --short`

Expected: only intended Task 11 files are modified or untracked before the final commit.

- [ ] **Step 6: Review roadmap coverage and commit portfolio release**

Confirm every included requirement maps to an implemented module, test, README section, or generated report. Confirm every excluded item appears only under the future roadmap. Review `git diff --stat` and the full diff for accidental changes or generated caches.

Commit:

```bash
git add README.md assets reports scripts tests/test_cli.py
git commit -m "docs: complete CaroMind portfolio release"
```

- [ ] **Step 7: Record exact handoff evidence**

Run after the commit:

```bash
git status --short --branch
git log --oneline --decorate -12
python -m pytest -q
python -m analytics.benchmark --depth 3
```

The final report must quote the fresh test count, benchmark move/score/node/prune/time output, evaluation seed and results, commit list, run commands, and known limitations. Do not claim completion if any command fails.
