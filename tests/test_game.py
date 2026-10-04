import chess
import chess.pgn

from chess_arena import game
from chess_arena.config import Clock


def action(g, uci, action_id=None, version=None):
    return {
        "game_id": g["id"],
        "attempt_id": g["attempt_id"],
        "position_version": g["version"] if version is None else version,
        "action_id": action_id or f"move-{g['version']}",
        "action": "move",
        "uci": uci,
    }


def play(g, uci, at):
    colour = game.side(game.board_of(g))
    return game.apply_action(g, g[colour], action(g, uci), at, 3)


def test_only_mover_clock_runs_and_increment_is_exactly_once():
    g = game.new_game("a", "b", Clock(white=10, black=10, increment=2), 100)
    assert game.balances(g, 103) == {"white": 7, "black": 10}
    move = action(g, "e2e4", "once")
    first = game.apply_action(g, "a", move, 103, 3)
    assert first["accepted"]
    assert game.balances(g, 105) == {"white": 9, "black": 8}
    assert game.apply_action(g, "a", move, 105, 3) == first
    assert g["moves"] == ["e2e4"]
    assert g["remaining"]["white"] == 9
    assert game.apply_action(g, "a", move | {"uci": "d2d4"}, 105, 3)["reason"] == "action_id_reused"


def test_rejected_move_keeps_board_and_clock_running():
    g = game.new_game("a", "b", Clock(white=10, black=10), 100)
    bad = action(g, "e2e5", "bad")
    result = game.apply_action(g, "a", bad, 102, 2)
    assert result["reason"] == "illegal_move"
    assert g["version"] == 0 and not g["moves"]
    assert game.balances(g, 105)["white"] == 5
    game.apply_action(g, "a", bad, 104, 2)
    assert g["invalid"]["white"] == 1
    assert game.apply_action(g, "a", action(g, "invalid", "bad2"), 105, 2)["status"] == "ended"
    assert g["result"] == "0-1" and g["reason"] == "invalid_attempt_limit"


def test_stale_opponent_and_wrong_attempt_cannot_commit():
    g = game.new_game("a", "b", Clock(white=10, black=10), 0)
    assert game.apply_action(g, "b", action(g, "e2e4"), 1, 3)["reason"] == "not_your_turn"
    assert play(g, "e2e4", 2)["accepted"]
    assert (
        game.apply_action(g, "b", action(g, "e7e5", "stale", version=0), 3, 3)["reason"]
        == "stale_position"
    )
    wrong = action(g, "e7e5", "wrong") | {"attempt_id": "old"}
    assert game.apply_action(g, "b", wrong, 4, 3)["reason"] == "wrong_attempt"
    assert g["invalid"]["black"] == 0


def test_deadline_boundary_is_strict():
    g = game.new_game("a", "b", Clock(white=10, black=10, increment=2), 100)
    assert not play(g, "e2e4", 110)["accepted"]
    assert g["result"] == "0-1" and not g["moves"]


def test_suspension_freezes_clocks_and_preserves_position():
    g = game.new_game("a", "b", Clock(white=10, black=10), 100)
    game.suspend(g, 103, "outage")
    assert game.balances(g, 999) == {"white": 7, "black": 10}
    assert play(g, "e2e4", 999)["reason"] == "suspended"
    game.resume(g, 1000)
    assert game.balances(g, 1002)["white"] == 5
    assert g["barrier"] == 1


def test_threefold_draw_requires_current_third_position():
    g = game.new_game("a", "b", Clock(white=100, black=100), 0)
    sequence = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]
    for i, move in enumerate(sequence):
        assert play(g, move, i + 1)["accepted"]
    assert game.board_of(g).can_claim_threefold_repetition()
    assert g["status"] == "running"  # Future claim is not current repetition.
    play(g, "f6g8", 8)
    assert g["result"] == "1/2-1/2" and g["reason"] == "threefold_repetition"


def test_fifty_move_draw_is_not_a_future_claim():
    fen = "8/8/5k2/8/8/2K5/8/R7 w - - 99 50"
    g = game.new_game("a", "b", Clock(white=100, black=100), 0, initial_fen=fen)
    assert game.board_of(g).can_claim_fifty_moves()
    assert g["status"] == "running"
    play(g, "a1a2", 1)
    assert g["reason"] == "fifty_moves"


def test_checkmate_precedes_fifty_move_counter():
    g = game.new_game(
        "a", "b", Clock(white=100, black=100), 0, initial_fen="7k/8/5KQ1/8/8/8/8/8 w - - 99 50"
    )
    assert play(g, "g6g7", 1)["accepted"]
    assert g["reason"] == "checkmate" and g["result"] == "1-0"


def test_promotions_castling_and_en_passant_use_rules_library():
    promotion = game.new_game(
        "a", "b", Clock(white=10, black=10), 0, initial_fen="7k/P7/8/8/8/8/8/7K w - - 0 1"
    )
    assert play(promotion, "a7a8q", 1)["accepted"]
    g = game.new_game("a", "b", Clock(white=100, black=100), 0)
    for i, move in enumerate(
        ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6", "e7e6", "g1f3", "g8f6", "f1e2", "f8e7", "e1g1"]
    ):
        assert play(g, move, i + 1)["accepted"]
    assert game.board_of(g).piece_at(chess.G1).piece_type == chess.KING


def test_pgn_reconstructs_initial_fen_and_full_history():
    import io

    g = game.new_game("a", "b", Clock(white=100, black=100), 0)
    for i, move in enumerate(["e2e4", "e7e5", "g1f3"]):
        play(g, move, i + 1)
    replay = chess.pgn.read_game(io.StringIO(game.pgn(g)))
    assert [m.uci() for m in replay.mainline_moves()] == g["moves"]
    assert replay.end().board().fen() == game.board_of(g).fen()
