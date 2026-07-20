"""Desktop entry point for CaroMind AI."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from config import DEFAULT_BOARD_SIZE, SUPPORTED_BOARD_SIZES
from game.game_state import GameMode


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play CaroMind in a Pygame window")
    parser.add_argument(
        "--size",
        type=int,
        choices=SUPPORTED_BOARD_SIZES,
        default=DEFAULT_BOARD_SIZE,
        help="board size (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        type=GameMode,
        choices=(GameMode.HUMAN_VS_HUMAN,),
        default=GameMode.HUMAN_VS_HUMAN,
        help="game mode (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed reserved for deterministic AI play",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    # Keep Pygame loading at the desktop boundary so headless engine users do
    # not import it through configuration or domain modules.
    from ui.pygame_app import PygameApp

    PygameApp(size=args.size, mode=args.mode, seed=args.seed).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
