"""Separate chess results, participant problems and organizer failures."""

from collections import Counter


def rehearsal_diagnostics(evidence):
    games, traces = evidence["games"], evidence["inference"]
    return {
        "game_outcomes": dict(Counter(g.get("reason") for g in games)),
        "clock_losses": [g["id"] for g in games if g.get("reason") in ("timeout", "timeout_insufficient_material")],
        "harness_forfeits": [g["id"] for g in games if g.get("reason") in ("harness_failure", "invalid_attempt_limit")],
        "invalid_games": [g["id"] for g in games if g["status"] == "invalid"],
        "harness_diagnostics": [g["id"] for g in games if any(v.get("stderr") or v.get("exit_code") not in (None, 0) for v in g.get("harness_diagnostics", {}).values())],
        "harness_timeout_stalls": [g["id"] for g in games if g.get("reason") in ("timeout", "timeout_insufficient_material") and any("TimeoutError" in v.get("stderr", "") for v in g.get("harness_diagnostics", {}).values())],
        "invalid_actions": sum(sum(g.get("invalid", {}).values()) for g in games),
        "organizer_failures": [t["id"] for t in traces if t["status"] == "failed" and t.get("failure_kind") != "invalid_input"],
        "input_failures": [t["id"] for t in traces if t["status"] == "failed" and t.get("failure_kind") == "invalid_input"],
        "invalid_outputs": dict(Counter(t.get("selection_reason", "unclassified_legacy_output") for t in traces if t["status"] == "completed" and t.get("selection_status") != "not_applicable" and (t.get("selection_status") == "invalid" or t.get("selected_move") is None))),
        "inference_statuses": dict(Counter(t["status"] for t in traces)),
    }
