# CaroMind AI

An explainable desktop implementation of Gomoku (Caro), built with Pygame and adversarial-search agents.

![CaroMind AI desktop interface showing the board, heatmap, and AI analysis](assets/demo.png)

## Overview

CaroMind AI is a local two-player Gomoku game for players who want to play against an AI and for engineers who want to inspect how an adversarial-search decision is made. It supports human and AI matches on 15 × 15 or 20 × 20 boards, then exposes the selected move, candidate ranking, principal variation, and search metrics in the desktop interface.

The project keeps the rule engine independent of Pygame, runs AI work outside the UI loop, records completed desktop matches as JSONL, and includes repeatable evaluation and benchmark tools. Its AI is rule-based search; it does not train a model or call an external AI service.

## Key Features

### Play modes and rules

- Play locally in **Human vs Human**, **Human vs AI**, or **AI vs AI** mode.
- Select a 15 × 15 or 20 × 20 desktop board, choose the human side, and restart or undo moves with mode-aware behavior.
- Pause and resume automated AI-vs-AI matches.
- Use freestyle Gomoku rules: X starts, and five or more contiguous stones win horizontally, vertically, or diagonally.
- Run a lightweight Human-vs-Human terminal interface backed by the same game engine.

### Explainable AI

- **Easy** selects a nearby legal move at random; a supplied seed makes its decision position-derived and reproducible.
- **Medium** checks immediate wins and blocks before applying a deterministic tactical heuristic.
- **Hard** performs fixed-depth Minimax with Alpha-Beta pruning, tactical ordering, bounded branching, and a cooperative deadline.
- **Expert** uses iterative-deepening Alpha-Beta search with principal-variation ordering and a bounded transposition table. Only the last fully completed depth is published.
- Visualize candidate scores as a normalized board heatmap and inspect the chosen move, evaluation, depth, nodes, prunes, table hits, elapsed time, and principal variation.

### Engineering and evaluation

- Keep game rules, search, orchestration, presentation, and Pygame rendering in separate modules.
- Execute at most one AI request in a background worker; private game-state copies, cancellation signals, and generation checks prevent stale decisions from being applied after an undo, restart, or setup change.
- Append one validated, versioned JSON record per completed desktop match.
- Run seeded AI tournaments and fixed-position Minimax-versus-Alpha-Beta comparisons that reject move or score mismatches.
- Include a headless renderer benchmark and a reproducible screenshot generated through the application renderer.

## Example Workflow

1. Start a Human-vs-AI game and choose a difficulty level.
2. Make a move on the board.
3. The controller submits a private copy of the position to the single AI worker.
4. The AI returns an immutable decision containing a legal move, ranked candidates, a principal variation, and metrics.
5. The UI applies the current result, updates the board and heatmap, and logs the match to JSONL after a terminal result.

## How It Works

### Decision pipeline

```mermaid
flowchart LR
    P[Player input] --> UI[Pygame desktop UI]
    UI --> C[GameController]
    C <--> G[GameState and rules]
    C --> W[AICoordinator\nsingle background worker]
    W --> A[Easy / Medium / Hard / Expert agent]
    A --> D[AIDecision\nmove, candidates, PV, metrics]
    D --> C
    C --> L[JSONL match log\nwhen a game ends]
```

The game engine owns board state, turn validation, win detection, draw detection, undo, and immutable snapshots. UI code reads those snapshots rather than implementing game rules itself.

For a search turn, the agent generates nearby legal candidates (using the board center on an empty board), ranks them with the shared pattern evaluator, and then applies the strategy for its selected difficulty. Search agents work on a copied `GameState` and use make/undo during traversal. Their result is an `AIDecision` value consumed by the controller and presentation layer.

### AI pipeline

| Stage | Behavior |
| --- | --- |
| Input | The active board, side to move, and move history from `GameState`. |
| Candidate generation | Empty cells near existing stones; deterministic ordering and fallback to legal cells when needed. |
| Tactical evaluation | Pattern scores account for attack and defense, with center preference and local density used for move scoring. |
| Search | Hard uses fixed-depth Alpha-Beta; Expert iterates from shallow to deeper searches under a deadline and caches bounded search entries. |
| Output | A legal move plus candidate scores, evaluation, principal variation, and search metrics for the UI and analytics tools. |

## Architecture

| Component | Responsibility |
| --- | --- |
| `main.py` | Desktop CLI and installed `caromind` command. |
| `game/` | Board model, moves, Gomoku rules, game state, snapshots, and terminal UI. |
| `ai/` | Agent implementations, move generation, evaluator, shared search core, and transposition table. |
| `ui/` | Pygame lifecycle, responsive layout, rendering, controls, presentation models, and background AI coordination. |
| `analytics/` | Match-record validation, JSONL logging, seeded evaluation, and search benchmarks. |
| `tools/` and `scripts/` | Headless render benchmark and deterministic demo-image generation. |
| `tests/` | Unit, integration, CLI, package, renderer, analytics, and tactical-fixture tests. |

## Tech Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Language | Python 3.11+ | Application, game engine, AI, analytics, and tooling. |
| Desktop UI | Pygame `>=2.5,<3` | Rendering, input, layout, and event loop. |
| AI | Minimax, Alpha-Beta pruning, iterative deepening | Rule-based Gomoku move selection and analysis. |
| Persistence | UTF-8 JSONL | Append-only storage for completed desktop matches. |
| Testing and quality | pytest, pytest-cov, Ruff, mypy | Automated checks, coverage, linting, formatting, and incremental type checking. |
| Packaging | setuptools / `python -m build` | Wheel and source-distribution builds. |

## Quick Start

### Prerequisites

- Python 3.11 or newer
- A desktop environment supported by Pygame

Clone and run the game:

```powershell
git clone https://github.com/QuangVuDuc006/caro-mind.git
cd caro-mind

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python main.py
```

On macOS or Linux, activate the virtual environment with:

```bash
source .venv/bin/activate
```

The default desktop session starts as a 15 × 15 Human-vs-Human game. Use `python main.py --help` to view the available launch options.

### Launch examples

```powershell
# Play O against the Expert AI on a 20 × 20 board.
python main.py --size 20 --mode human_vs_ai --difficulty expert --side o --seed 9

# Watch two Hard agents play, one decision at a time.
python main.py --mode ai_vs_ai --difficulty hard --seed 20260720

# Run the shared engine without Pygame.
python -m game.terminal --size 15
```

The desktop accepts the modes `human_vs_human`, `human_vs_ai`, and `ai_vs_ai`; available AI levels are `easy`, `medium`, `hard`, and `expert`. Terminal moves use one-based coordinates, for example `8 9`; its commands are `undo`, `restart`, and `quit`.

### Install as a package or build distributions

```powershell
python -m pip install .
caromind --help

python -m pip install -r requirements-dev.txt
python -m build
```

## Configuration

No `.env` file, database, or external service is required. The desktop app reads these optional environment variables:

| Variable | Required | Description | Example |
| --- | --- | --- | --- |
| `CAROMIND_DATA_DIR` | No | Absolute directory in which completed-match records are written as `matches.jsonl`. | `D:\CaroMindData` |
| `CAROMIND_REDUCED_MOTION` | No | Set to `1` to disable move animation. | `1` |

Without `CAROMIND_DATA_DIR`, completed desktop matches are stored under `%LOCALAPPDATA%\CaroMind\matches.jsonl` on Windows; otherwise the application uses `XDG_DATA_HOME` when configured, then `~/.local/share/caromind/matches.jsonl`.

## Analytics and Evaluation

### Seeded AI evaluation

Run an alternating-side tournament and write a machine-readable report:

```powershell
python -m analytics.evaluation `
  --agent-a easy --agent-b medium `
  --games 20 --size 9 --seed 20260720 --move-cap 81 `
  --output reports/evaluation.json
```

The runner alternates Agent A between X and O, derives a predictable seed for each game, emits strict JSON to standard output, and can persist the same report to `--output`. For non-time-limited Easy/Medium evaluations, move sequences and outcomes are reproducible from the same configuration and seed. The checked-in Easy-vs-Medium evidence at seed 20260720 remains reproducible in [`reports/evaluation.json`](reports/evaluation.json).

### Search benchmark

```powershell
python -m analytics.benchmark --depth 3 --output reports/benchmark.json
```

This compares plain Minimax and Alpha-Beta on three fixed legal positions with the same depth, candidate radius, and Top-K limit. A mismatch in selected move or score fails the run; elapsed time is reported as informational data. The checked-in report is available at [`reports/benchmark.json`](reports/benchmark.json).

## Testing and Quality Checks

Install development dependencies, then run the checks locally:

```powershell
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m ruff format --check .
python -m compileall -q .
python -m pytest --cov --cov-report=term-missing
python -m mypy
python -m build
```

The repository collects 465 automated tests across the game engine, AI agents, worker coordination, renderer, evaluation reports, package boundary, and CLI. The checked-in release verification records 465 passed. GitHub Actions is configured to run the quality gates on Ubuntu and Windows with Python 3.11 and 3.12, including dependency auditing, SBOM generation, package builds, and an installed-wheel Pygame smoke test.

## Project Structure

```text
caro-mind/
├── ai/           # Agents, evaluator, search core, and transposition table
├── analytics/    # JSONL models/logging, evaluations, and benchmarks
├── assets/       # Reproducible desktop screenshot
├── game/         # Board, rules, state, errors, and terminal runner
├── reports/      # Checked-in evaluation and benchmark evidence
├── scripts/      # Deterministic demo capture
├── tests/        # Automated test suite
├── tools/        # Renderer benchmark tooling
├── ui/           # Pygame app, rendering, layout, and controller
├── config.py     # Application and AI defaults
└── main.py       # Desktop entry point
```

## Roadmap

- Extend paired, seeded tournament evaluation across the built-in agents with alternating openings and explicit timeout or invalid-move reporting.
- Capture native 15 × 15 and 20 × 20 timing evidence in addition to the current headless renderer measurements.
- Explore additional AI research directions such as Monte Carlo Tree Search, reinforcement learning, or neural policy/value approaches.
- Investigate web and online-multiplayer delivery models while retaining the display-independent game engine.

## Known Limitations

- The game implements freestyle five-or-more Gomoku. Tournament-specific forbidden-move, overline, and blocked-end rules are not included.
- Desktop setup controls support 15 × 15 and 20 × 20 boards; smaller sizes are used by tests and analytics fixtures.
- Hard (2-second) and Expert (3-second) evaluations use wall-clock deadlines. Near a deadline, depth, selected move, and outcome may vary with machine load.
- Completed-match logs are stored locally in the default setup.

## Contributing

<!-- Add contribution guidelines and a code of conduct when they are available. -->

## License

<!-- Add license information before distributing the project under a license. -->
