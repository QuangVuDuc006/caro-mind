"""CaroMind's focused dark game palette and shared visual tokens."""

from typing import Final

Color = tuple[int, int, int]

BACKGROUND: Final[Color] = (10, 14, 18)
SURFACE: Final[Color] = (19, 25, 33)
SURFACE_SOFT: Final[Color] = (24, 31, 40)
SURFACE_RAISED: Final[Color] = (31, 39, 49)
BORDER: Final[Color] = (52, 62, 73)
TEXT: Final[Color] = (238, 240, 242)
TEXT_MUTED: Final[Color] = (157, 166, 176)
TEXT_FAINT: Final[Color] = (112, 123, 135)
ACCENT: Final[Color] = (230, 91, 70)
ACCENT_HOVER: Final[Color] = (241, 109, 86)
ACCENT_PRESSED: Final[Color] = (211, 75, 57)
ACCENT_TEXT: Final[Color] = (28, 17, 14)
ERROR: Final[Color] = (239, 121, 112)

BOARD: Final[Color] = (222, 190, 143)
BOARD_EDGE: Final[Color] = (151, 113, 72)
BOARD_SHADOW: Final[Color] = (4, 7, 10)
GRID: Final[Color] = (100, 75, 51)
X_STONE: Final[Color] = (30, 35, 40)
O_STONE: Final[Color] = (248, 241, 226)
O_OUTLINE: Final[Color] = (112, 86, 60)

RADIUS_CONTROL: Final[int] = 9
RADIUS_PANEL: Final[int] = 16
TRANSITION_MS: Final[int] = 200

FONT_NAME: Final[str] = "bahnschrift,avenir next,dejavusans"
FONT_MONO: Final[str] = "cascadia mono,consolas,dejavusansmono"
