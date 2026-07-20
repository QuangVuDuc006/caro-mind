"""Pure candidate-score normalization and heatmap color helpers."""

from collections.abc import Mapping

Position = tuple[int, int]
RGBA = tuple[int, int, int, int]

COOL_RGBA: RGBA = (54, 116, 181, 88)
WARM_RGBA: RGBA = (238, 88, 68, 152)


def score_intensity(score: float, minimum: float, maximum: float) -> float:
    """Return a min-max normalized score clamped to the unit interval."""

    if minimum == maximum:
        return 1.0
    value = (score - minimum) / (maximum - minimum)
    return max(0.0, min(1.0, value))


def normalize_scores(scores: Mapping[Position, float]) -> dict[Position, float]:
    """Normalize a position-to-score mapping without mutating the input."""

    if not scores:
        return {}
    minimum = min(scores.values())
    maximum = max(scores.values())
    return {
        position: score_intensity(score, minimum, maximum)
        for position, score in scores.items()
    }


def heat_color(intensity: float) -> RGBA:
    """Interpolate a clamped intensity between cool and warm RGBA colors."""

    amount = max(0.0, min(1.0, intensity))
    return tuple(
        round(cool + (warm - cool) * amount)
        for cool, warm in zip(COOL_RGBA, WARM_RGBA, strict=True)
    )
