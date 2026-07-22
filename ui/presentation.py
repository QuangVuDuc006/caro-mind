"""Pure presentation values derived from controller and AI state."""

from dataclasses import dataclass
from enum import Enum

from ai.models import AIDecision
from config import WIN_SCORE
from game.constants import PLAYER_X
from game.game_state import GameMode, GameResult, GameSnapshot

from .game_controller import ControllerIssue, IssueKind, NoticeKind
from .heatmap import normalize_scores


class StatusTone(str, Enum):
    """Semantic color role resolved to concrete colors by the Pygame layer."""

    TEXT = "text"
    ACCENT = "accent"
    MUTED = "muted"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class StatusView:
    """Immutable title/detail presentation for the match status panel."""

    title: str
    detail: str
    tone: StatusTone
    detail_tone: StatusTone = StatusTone.MUTED


@dataclass(frozen=True, slots=True)
class AnalysisCandidate:
    """One formatted candidate row in AI analysis."""

    rank: int
    move: str
    score: str
    line: str


@dataclass(frozen=True, slots=True)
class AnalysisView:
    """Immutable formatted AI analysis consumed by text and Pygame views."""

    title: str
    summary: str
    empty_message: str | None
    selected_move: str
    evaluation: str
    depth: str
    elapsed: str
    metrics_detail: str
    principal_variation: str
    candidates: tuple[AnalysisCandidate, ...]
    lines: tuple[str, ...]


def coordinate(move: tuple[int, int] | None) -> str:
    if move is None:
        return "--"
    return f"{move[0] + 1},{move[1] + 1}"


def format_evaluation(value: float) -> str:
    if value >= WIN_SCORE * 0.9:
        return "Winning move"
    if value <= -WIN_SCORE * 0.9:
        return "Forced loss"
    return f"{value:+.2f}"


def last_move_text(snapshot: GameSnapshot) -> str:
    if not snapshot.moves:
        return "X opens the game."
    row, column = snapshot.moves[-1].position
    return f"Last move · row {row + 1}, column {column + 1}"


def mode_label(mode: GameMode) -> str:
    return {
        GameMode.HUMAN_VS_HUMAN: "Human vs Human",
        GameMode.HUMAN_VS_AI: "Human vs AI",
        GameMode.AI_VS_AI: "AI vs AI",
    }[mode]


def derive_status_view(
    snapshot: GameSnapshot,
    *,
    mode: GameMode,
    is_human_turn: bool,
    is_ai_turn: bool,
    pending: bool,
    paused: bool,
    issue: ControllerIssue | None,
    notice: NoticeKind | None,
    status_message: str,
) -> StatusView:
    """Map controller state to stable status copy and semantic tones."""

    detail_tone = StatusTone.ERROR if issue is not None else StatusTone.MUTED
    if issue is not None:
        detail = issue.message
    elif pending:
        detail = f"Evaluating the {snapshot.size} x {snapshot.size} position."
    elif paused and mode is GameMode.AI_VS_AI:
        detail = "The automatic match is waiting."
    elif snapshot.result is GameResult.DRAW:
        detail = "The board is full. Start another match."
    elif snapshot.result is not GameResult.IN_PROGRESS:
        detail = "Five in a row. Play again when ready."
    else:
        detail = status_message or last_move_text(snapshot)

    if issue is not None and issue.kind is IssueKind.MATCH_LOG:
        return StatusView(
            "Match log unavailable",
            detail,
            StatusTone.ERROR,
            detail_tone,
        )
    if snapshot.result is GameResult.X_WINS:
        return StatusView("X wins", detail, StatusTone.ACCENT, detail_tone)
    if snapshot.result is GameResult.O_WINS:
        return StatusView("O wins", detail, StatusTone.ACCENT, detail_tone)
    if snapshot.result is GameResult.DRAW:
        return StatusView("Draw", detail, StatusTone.TEXT, detail_tone)
    if issue is not None:
        return StatusView("AI needs attention", detail, StatusTone.ERROR, detail_tone)
    if notice is NoticeKind.RESTARTED and not snapshot.moves:
        return StatusView("Match restarted", detail, StatusTone.ACCENT, detail_tone)
    if paused and mode is GameMode.AI_VS_AI:
        return StatusView("Paused", detail, StatusTone.MUTED, detail_tone)
    if pending or is_ai_turn:
        return StatusView("AI is thinking", detail, StatusTone.ACCENT, detail_tone)
    if mode is GameMode.HUMAN_VS_AI and is_human_turn:
        return StatusView("Your turn", detail, StatusTone.TEXT, detail_tone)
    player = "X" if snapshot.current_player == PLAYER_X else "O"
    return StatusView(f"{player} to move", detail, StatusTone.TEXT, detail_tone)


def _analysis_title(issue: ControllerIssue | None) -> str:
    if issue is None:
        return "AI analysis"
    if issue.kind is IssueKind.AI:
        return "AI action needed"
    return "Match log unavailable"


def derive_analysis_view(
    decision: AIDecision | None,
    *,
    pending: bool,
    issue: ControllerIssue | None,
) -> AnalysisView:
    """Format one optional AI decision for compact and expanded presentation."""

    title = _analysis_title(issue)
    if decision is None:
        empty_message = "Thinking now..." if pending else "No AI decision yet."
        lines: tuple[str, ...] = (
            "AI thinking..." if pending else "No AI decision yet.",
        )
        return AnalysisView(
            title=title,
            summary="AI analysis will appear after its first move.",
            empty_message=empty_message,
            selected_move="--",
            evaluation="--",
            depth="0",
            elapsed="0.0 ms",
            metrics_detail="0 nodes   0 prunes   0 hits",
            principal_variation="",
            candidates=(),
            lines=lines,
        )

    metrics = decision.metrics
    selected_move = coordinate(decision.move)
    evaluation = format_evaluation(decision.evaluation)
    principal_variation = " > ".join(
        coordinate(position) for position in decision.principal_variation
    )
    ranked = sorted(
        decision.candidates,
        key=lambda candidate: (-candidate.score, candidate.move),
    )[:5]
    candidates = tuple(
        AnalysisCandidate(
            rank=rank,
            move=coordinate(candidate.move),
            score=format_evaluation(candidate.score),
            line=(f"#{rank}  {coordinate(candidate.move)}  {candidate.score:+.2f}"),
        )
        for rank, candidate in enumerate(ranked, start=1)
    )
    lines = (
        f"Selected {selected_move}  |  Evaluation {evaluation}",
        f"Depth {metrics.depth}  |  Nodes {metrics.nodes:,}",
        f"Prunes {metrics.prunes:,}  |  Table hits {metrics.table_hits:,}",
        f"Elapsed {metrics.elapsed_seconds * 1000:.1f} ms",
        f"PV {principal_variation or '--'}",
        "Top candidates",
        *(candidate.line for candidate in candidates),
    )
    return AnalysisView(
        title=title,
        summary=f"Last AI move {selected_move}  Evaluation {evaluation}",
        empty_message=None,
        selected_move=selected_move,
        evaluation=evaluation,
        depth=str(metrics.depth),
        elapsed=f"{metrics.elapsed_seconds * 1000:.1f} ms",
        metrics_detail=(
            f"{metrics.nodes:,} nodes   {metrics.prunes:,} prunes   "
            f"{metrics.table_hits:,} hits"
        ),
        principal_variation=principal_variation,
        candidates=candidates,
        lines=lines,
    )


def decision_heatmap(decision: AIDecision | None) -> dict[tuple[int, int], float]:
    if decision is None:
        return {}
    return normalize_scores(
        {candidate.move: candidate.score for candidate in decision.candidates}
    )


__all__ = [
    "AnalysisCandidate",
    "AnalysisView",
    "StatusTone",
    "StatusView",
    "coordinate",
    "decision_heatmap",
    "derive_analysis_view",
    "derive_status_view",
    "format_evaluation",
    "last_move_text",
    "mode_label",
]
