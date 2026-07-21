"""Immutable application defaults shared across the project."""

from types import MappingProxyType

DEFAULT_BOARD_SIZE = 15
SUPPORTED_BOARD_SIZES = (15, 20)
WIN_LENGTH = 5

DEFAULT_WINDOW_SIZE = (1180, 760)
MIN_WINDOW_SIZE = (880, 600)
TARGET_FPS = 60

AI_DIFFICULTIES = ("easy", "medium", "hard", "expert")
DEFAULT_AI_DIFFICULTY = "medium"
DEFAULT_HUMAN_SIDE = "x"
DEFAULT_MATCH_LOG_PATH = "logs/matches.jsonl"

# Explainable AI evaluation weights. Terminal values deliberately dominate the
# maximum possible sum of non-terminal patterns on a supported board.
WIN_SCORE = 1_000_000_000.0
DEFENSE_WEIGHT = 1.15
CENTER_WEIGHT = 2.0
LOCAL_DENSITY_WEIGHT = 4.0
PATTERN_SCORES = MappingProxyType({
    (5, 0): 1_000_000.0,
    (4, 2): 100_000.0,
    (4, 1): 10_000.0,
    (3, 2): 5_000.0,
    (3, 1): 500.0,
    (2, 2): 100.0,
    (2, 1): 10.0,
    (1, 2): 1.0,
    (1, 1): 0.5,
})

EASY_CANDIDATE_RADIUS = 1
MEDIUM_CANDIDATE_RADIUS = 2

HARD_SEARCH_DEPTH = 3
HARD_CANDIDATE_RADIUS = 2
HARD_SEARCH_TOP_K = 8
HARD_TIME_LIMIT_SECONDS = 2.0

EXPERT_SEARCH_MAX_DEPTH = 4
EXPERT_TIME_LIMIT_SECONDS = 3.0
EXPERT_CANDIDATE_RADIUS = 2
EXPERT_SEARCH_TOP_K_BY_DEPTH = MappingProxyType({1: 4, 2: 6, 3: 8, 4: 10})
EXPERT_TRANSPOSITION_TABLE_SIZE = 50_000
