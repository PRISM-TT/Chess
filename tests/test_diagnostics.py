from chess_arena.diagnostics import rehearsal_diagnostics


def test_chess_timeout_is_an_outcome_not_an_organizer_failure():
    report = rehearsal_diagnostics({
        "games": [{"id": "g", "status": "ended", "reason": "timeout", "invalid": {"white": 0, "black": 0}}],
        "inference": [{"id": "r", "status": "completed", "selected_move": None, "selection_status": "invalid", "selection_reason": "candidate_index_out_of_range"}],
    })
    assert report["clock_losses"] == ["g"]
    assert not report["organizer_failures"] and not report["harness_forfeits"]
    assert report["invalid_outputs"] == {"candidate_index_out_of_range": 1}


def test_infrastructure_input_and_harness_failures_are_separate():
    report = rehearsal_diagnostics({
        "games": [{"id": "g", "status": "ended", "reason": "harness_failure", "invalid": {"white": 1}, "harness_diagnostics": {"e": {"stderr": "Traceback", "exit_code": 1}}}],
        "inference": [{"id": "infra", "status": "failed", "failure_kind": "organizer_service"}, {"id": "input", "status": "failed", "failure_kind": "invalid_input"}],
    })
    assert report["organizer_failures"] == ["infra"]
    assert report["input_failures"] == ["input"]
    assert report["harness_forfeits"] == report["harness_diagnostics"] == ["g"]
    assert report["invalid_actions"] == 1


def test_timeout_after_callback_exception_is_flagged_as_a_harness_stall():
    report = rehearsal_diagnostics({"games": [{"id": "stalled", "status": "ended",
        "reason": "timeout", "harness_diagnostics": {"e": {"exit_code": 0,
        "stderr": "Traceback\nTimeoutError: Inference budget expired"}}}], "inference": []})
    assert report["harness_timeout_stalls"] == ["stalled"]
    assert not report["organizer_failures"]
