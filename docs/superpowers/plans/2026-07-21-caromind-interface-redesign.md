# CaroMind Interface Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Center every board layer on Caro cells and turn the existing Pygame dashboard into a focused, responsive game interface.

**Architecture:** Keep the existing game, AI, and controller boundaries. Make `BoardGeometry` the sole pixel mapping layer, add winning cells to immutable snapshots, and compose the redesigned Pygame renderer and sidebar from existing controls.

**Tech Stack:** Python 3.11+, Pygame 2.5+, Pytest 8.x

## Global Constraints

- Do not change AI search behavior, game rules, or `(row, column)` ordering.
- Support every configured board size without board-specific coordinate constants.
- Draw `N + 1` boundary lines for an `N x N` board.
- Preserve all existing modes, setup controls, undo, pause, restart, heatmap, and analytics.
- Add no runtime dependency.
- Keep all visible UI copy in English and use no em-dash characters.

---

### Task 1: Shared board geometry

**Files:**
- Modify: `ui/layout.py`
- Modify: `tests/test_ui_layout.py`

**Interfaces:**
- Produces: `BoardGeometry.cell_to_center(row, column)`, `cell_to_rect(row, column)`, `point_to_cell(x, y)`, `is_cell_inside_board(row, column)`, and `grid_lines()`.

- [ ] Write tests for corner centers, rect bounds, half-open pointer bounds, and `N + 1` line coordinates.
- [ ] Run `python -m pytest -q tests/test_ui_layout.py` and verify the new API tests fail because the methods are missing.
- [ ] Implement the methods and retain `cell_center`/`cell_at` compatibility aliases.
- [ ] Re-run the focused test and verify it passes.

### Task 2: Winning-cell snapshot data

**Files:**
- Modify: `game/rules.py`
- Modify: `game/game_state.py`
- Modify: `tests/test_rules.py`
- Modify: `tests/test_game_state.py`

**Interfaces:**
- Produces: `winning_line_from(board, row, col, win_length=5) -> tuple[tuple[int, int], ...]` and `GameSnapshot.winning_cells`.

- [ ] Write failing horizontal, vertical, diagonal, and non-winning line tests.
- [ ] Run the focused rules/state tests and verify failures identify the missing API.
- [ ] Implement line collection and expose the immutable result on snapshots without changing result calculation.
- [ ] Re-run focused tests and verify they pass.

### Task 3: Cell-based renderer

**Files:**
- Modify: `ui/board_renderer.py`
- Modify: `tests/test_pygame_smoke.py`

**Interfaces:**
- Consumes: shared geometry and `GameSnapshot.winning_cells`.
- Produces: cell-boundary grid, cell heatmap, hover preview, last-move cell marker, winning-cell state, and center-to-center winning line.

- [ ] Add renderer pixel assertions for a corner piece, a cell heatmap, boundary grid, and winning endpoints.
- [ ] Run focused smoke tests and verify the old renderer fails the boundary-grid assertions.
- [ ] Replace renderer-local coordinate math with `BoardGeometry` calls and add the required visual states.
- [ ] Re-run focused tests and verify they pass.

### Task 4: Responsive game shell and controls

**Files:**
- Modify: `config.py`
- Modify: `ui/theme.py`
- Modify: `ui/components.py`
- Modify: `ui/pygame_app.py`
- Modify: `tests/test_pygame_smoke.py`

**Interfaces:**
- Produces: desktop two-column and narrow one-column reflow, clear action hierarchy, focus-visible controls, collapsed analytics, and contextual status copy.

- [ ] Add failing tests for narrow layout, analytics disclosure, disabled board input, and status labels.
- [ ] Run the focused tests and verify failures describe current behavior.
- [ ] Implement semantic tokens, responsive reflow, keyboard focus/activation, disclosure behavior, formatted evaluation labels, and 180-220 ms piece entry.
- [ ] Re-run focused tests and verify all modes and controls still work.

### Task 5: Evidence and pre-flight

**Files:**
- Modify: `scripts/capture_demo.py`
- Modify: `assets/demo.png`
- Modify: `README.md` only if visible controls or verified test count changes.

**Interfaces:**
- Produces: deterministic desktop screenshot and narrow-layout verification image.

- [ ] Run `python -m pytest -q` and record the exact pass count.
- [ ] Run `python -m compileall -q game ai analytics ui main.py config.py` and require exit code 0.
- [ ] Run `python scripts/capture_demo.py` and inspect the generated desktop image.
- [ ] Render a narrow screenshot and inspect board centering, control containment, and text fitting.
- [ ] Run the Taste pre-flight checklist against theme, accent, shapes, copy, interaction states, motion, and responsive layout.
