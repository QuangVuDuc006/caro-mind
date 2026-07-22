from ai.models import AIDecision, CandidateScore, SearchMetrics
from game.game_state import GameMode, GameState
from ui.game_controller import ControllerIssue, IssueKind, NoticeKind
from ui.presentation import (
    StatusTone,
    derive_analysis_view,
    derive_status_view,
    decision_heatmap,
    format_evaluation,
    last_move_text,
)


def _status(controller_state: GameState, **overrides):
    values = {
        "mode": controller_state.mode,
        "is_human_turn": True,
        "is_ai_turn": False,
        "pending": False,
        "paused": False,
        "issue": None,
        "notice": None,
        "status_message": "",
    }
    values.update(overrides)
    return derive_status_view(controller_state.snapshot(), **values)


def _decision() -> AIDecision:
    return AIDecision(
        move=(7, 7),
        evaluation=12.5,
        candidates=(
            CandidateScore((7, 3), 8.5),
            CandidateScore((7, 0), 11.5),
            CandidateScore((7, 7), 12.5),
            CandidateScore((7, 2), 9.5),
            CandidateScore((7, 1), 10.5),
            CandidateScore((7, 4), 7.5),
        ),
        metrics=SearchMetrics(
            depth=3,
            nodes=40,
            prunes=9,
            table_hits=4,
            elapsed_seconds=0.125,
        ),
        principal_variation=((7, 7), (7, 8)),
        agent_name="metrics-ai",
    )


def test_status_matrix_covers_human_ai_paused_and_restart_notice():
    human = GameState(mode=GameMode.HUMAN_VS_AI)
    assert _status(human).title == "Your turn"

    human.make_move(7, 7)
    thinking = _status(
        human,
        is_human_turn=False,
        is_ai_turn=True,
        pending=True,
    )
    assert thinking.title == "AI is thinking"
    assert thinking.detail == "Evaluating the 15 x 15 position."
    assert thinking.tone is StatusTone.ACCENT

    automatic = GameState(mode=GameMode.AI_VS_AI)
    paused = _status(
        automatic,
        is_human_turn=False,
        is_ai_turn=True,
        paused=True,
    )
    assert paused.title == "Paused"
    assert paused.detail == "The automatic match is waiting."
    assert paused.tone is StatusTone.MUTED

    restarted = _status(
        GameState(),
        notice=NoticeKind.RESTARTED,
        status_message="copy can change without changing semantics",
    )
    assert restarted.title == "Match restarted"
    assert restarted.detail == "copy can change without changing semantics"


def test_status_prioritizes_typed_issues_and_terminal_results():
    state = GameState()
    ai_issue = ControllerIssue(IssueKind.AI, "AI error · failed", True)
    ai_status = _status(state, issue=ai_issue)
    assert ai_status.title == "AI needs attention"
    assert ai_status.detail == ai_issue.message
    assert ai_status.detail_tone is StatusTone.ERROR

    for column in range(4):
        state.make_move(3, column)
        state.make_move(4, column)
    state.make_move(3, 4)
    winner = _status(state, is_human_turn=False)
    assert winner.title == "X wins"
    assert winner.detail == "Five in a row. Play again when ready."

    log_issue = ControllerIssue(IssueKind.MATCH_LOG, "Match log error · disk", False)
    unavailable = _status(state, issue=log_issue, is_human_turn=False)
    assert unavailable.title == "Match log unavailable"
    assert unavailable.detail == log_issue.message
    assert unavailable.tone is StatusTone.ERROR


def test_analysis_view_orders_top_five_and_formats_all_metrics():
    view = derive_analysis_view(_decision(), pending=False, issue=None)

    assert view.title == "AI analysis"
    assert view.summary == "Last AI move 8,8  Evaluation +12.50"
    assert view.selected_move == "8,8"
    assert view.evaluation == "+12.50"
    assert view.depth == "3"
    assert view.elapsed == "125.0 ms"
    assert view.metrics_detail == "40 nodes   9 prunes   4 hits"
    assert view.principal_variation == "8,8 > 8,9"
    assert tuple(candidate.move for candidate in view.candidates) == (
        "8,8",
        "8,1",
        "8,2",
        "8,3",
        "8,4",
    )
    assert all(f"#{rank}" in "\n".join(view.lines) for rank in range(1, 6))


def test_analysis_empty_and_issue_titles_are_semantic():
    idle = derive_analysis_view(None, pending=False, issue=None)
    thinking = derive_analysis_view(None, pending=True, issue=None)
    logging = derive_analysis_view(
        None,
        pending=False,
        issue=ControllerIssue(IssueKind.MATCH_LOG, "disk", False),
    )

    assert idle.empty_message == "No AI decision yet."
    assert idle.lines == ("No AI decision yet.",)
    assert thinking.empty_message == "Thinking now..."
    assert thinking.lines == ("AI thinking...",)
    assert logging.title == "Match log unavailable"


def test_decision_heatmap_is_empty_or_normalized_from_candidates():
    assert decision_heatmap(None) == {}
    heatmap = decision_heatmap(_decision())

    assert set(heatmap) == {candidate.move for candidate in _decision().candidates}
    assert min(heatmap.values()) == 0.0
    assert max(heatmap.values()) == 1.0


def test_evaluation_and_last_move_copy_are_owned_by_presentation():
    assert format_evaluation(999_999_999.0) == "Winning move"
    assert format_evaluation(-999_999_999.0) == "Forced loss"
    assert format_evaluation(12.5) == "+12.50"

    state = GameState()
    assert last_move_text(state.snapshot()) == "X opens the game."
    state.make_move(2, 3)
    assert last_move_text(state.snapshot()) == "Last move · row 3, column 4"
