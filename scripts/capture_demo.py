"""Render a deterministic CaroMind portfolio screenshot without a display."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_PATH = PROJECT_ROOT / "assets" / "demo.png"
WINDOW_SIZE = (1280, 800)


def _representative_decision():
    from ai.models import AIDecision, CandidateScore, SearchMetrics

    candidates = (
        CandidateScore((5, 7), 128_500.0),
        CandidateScore((4, 7), 120_240.0),
        CandidateScore((5, 6), 42_680.0),
        CandidateScore((6, 6), 18_420.0),
        CandidateScore((8, 6), 8_960.0),
        CandidateScore((9, 8), 4_210.0),
    )
    return AIDecision(
        move=(5, 7),
        evaluation=128_500.0,
        candidates=candidates,
        metrics=SearchMetrics(
            depth=4,
            nodes=18_742,
            prunes=5_386,
            table_hits=1_204,
            elapsed_seconds=0.842,
        ),
        principal_variation=((5, 7), (4, 7), (5, 6)),
        agent_name="Expert iterative Alpha-Beta",
    )


def capture(
    output_path: Path = OUTPUT_PATH,
    *,
    window_size: tuple[int, int] = WINDOW_SIZE,
    analytics_expanded: bool = True,
) -> Path:
    """Render and save the fixed 1280x800 application frame."""
    import pygame

    from game.game_state import GameMode
    from ui.pygame_app import PygameApp

    app = PygameApp(
        size=15,
        mode=GameMode.AI_VS_AI,
        difficulty="expert",
        seed=20260720,
    )
    try:
        app.reduced_motion = True
        app.analytics_expanded = analytics_expanded
        app.handle_event(
            pygame.event.Event(
                pygame.VIDEORESIZE,
                size=window_size,
                w=window_size[0],
                h=window_size[1],
            )
        )
        for move in (
            (7, 7),
            (7, 8),
            (6, 8),
            (8, 7),
            (6, 7),
            (8, 8),
            (5, 9),
            (9, 6),
            (5, 8),
            (9, 7),
        ):
            app.state.make_move(*move)
        app.apply_ai_decision(_representative_decision())
        app.toggle_pause()
        app.render()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(app.screen, output_path)
        return output_path
    finally:
        app.close()


def main() -> int:
    output_path = capture()
    print(output_path.relative_to(PROJECT_ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
