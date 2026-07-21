"""CaroMind's restrained dark desktop palette."""

from typing import Final

Color = tuple[int, int, int]

BACKGROUND: Final[Color] = (13, 17, 23)
SURFACE: Final[Color] = (22, 28, 37)
SURFACE_RAISED: Final[Color] = (29, 37, 48)
BORDER: Final[Color] = (51, 61, 75)
TEXT: Final[Color] = (238, 241, 245)
TEXT_MUTED: Final[Color] = (151, 161, 175)
ACCENT: Final[Color] = (238, 88, 68)
ACCENT_HOVER: Final[Color] = (248, 108, 86)
COOL: Final[Color] = (54, 116, 181)
ERROR: Final[Color] = (244, 111, 104)

BOARD: Final[Color] = (217, 187, 143)
BOARD_EDGE: Final[Color] = (164, 130, 87)
GRID: Final[Color] = (105, 79, 54)
X_STONE: Final[Color] = (28, 34, 42)
O_STONE: Final[Color] = (247, 242, 232)
O_OUTLINE: Final[Color] = (116, 94, 70)
LAST_MOVE: Final[Color] = (238, 88, 68)

FONT_NAME: Final[str] = "segoeui"
