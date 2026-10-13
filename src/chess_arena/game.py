"""Pure game transitions. Every timestamp is a trusted monotonic receipt time."""

import chess
import chess.pgn

from .config import Clock
from .store import digest, uid


def board_of(game):
    board = chess.Board(game["initial_fen"])
    for move in game["moves"]:
        board.push_uci(move)
    return board


def new_game(
    white,
    black,
    clock: Clock,
    now: float,
    *,
    initial_fen=chess.STARTING_FEN,
    attempt_id=None,
    game_id=None,
    boot_id="test",
    max_plies=None,
):
    board = chess.Board(initial_fen)
    if not board.is_valid():
        raise ValueError("Invalid starting position")
    game = {
        "id": game_id or uid("game"),
        "attempt_id": attempt_id or uid("attempt"),
        "white": white,
        "black": black,
        "initial_fen": initial_fen,
        "moves": [],
        "version": 0,
        "status": "running",
        "clock": clock.model_dump(),
        "remaining": {"white": clock.white, "black": clock.black},
        "anchor": now,
        "boot_id": boot_id,
        "invalid": {"white": 0, "black": 0},
        "actions": {},
        "result": None,
        "reason": None,
        "suspensions": [],
        "move_log": [],
        "max_plies": max_plies,
        "barrier": 0,
        "turn_charge_before_pause": 0,
    }
    adjudicate(game, board)
    return game


def side(board):
    return "white" if board.turn else "black"


def balances(game, now):
    result = dict(game["remaining"])
    if game["status"] == "running":
        colour = side(board_of(game))
        result[colour] = max(0, result[colour] - max(0, now - game["anchor"]))
    return result


def finish(game, result, reason):
    game.update(status="ended", result=result, reason=reason)


def win(game, colour, reason):
    finish(game, "1-0" if colour == "white" else "0-1", reason)


def adjudicate(game, board):
    # Immediate terminal results precede current-position draw counters.
    outcome = board.outcome(claim_draw=False)
    if outcome:
        finish(game, outcome.result(), outcome.termination.name.lower())
    elif board.is_repetition(3):
        finish(game, "1/2-1/2", "threefold_repetition")
    elif board.is_fifty_moves():
        finish(game, "1/2-1/2", "fifty_moves")
    elif game["max_plies"] and len(game["moves"]) >= game["max_plies"]:
        finish(game, "1/2-1/2", "published_ply_limit")


def tick(game, now):
    if game["status"] != "running":
        return False
    board = board_of(game)
    colour = side(board)
    # A complete action must arrive strictly before the deadline.
    if now - game["anchor"] >= game["remaining"][colour]:
        game["remaining"][colour] = 0
        winner = not board.turn
        if board.has_insufficient_material(winner):
            finish(game, "1/2-1/2", "timeout_insufficient_material")
        else:
            win(game, "white" if winner else "black", "timeout")
        return True
    return False


def observe(game, now, legal_moves=True):
    board = board_of(game)
    value = {
        "type": "position",
        "protocol": "chess.v1",
        "game_id": game["id"],
        "attempt_id": game["attempt_id"],
        "position_version": game["version"],
        "decision_id": f"{game['attempt_id']}:{game['version']}",
        "initial_fen": game["initial_fen"],
        "moves": game["moves"],
        "fen": board.fen(),
        "side_to_move": side(board),
        "white": game["white"],
        "black": game["black"],
        "status": game["status"],
        "clock": balances(game, now),
        "increment": game["clock"]["increment"],
        "result": game["result"],
        "reason": game["reason"],
        "barrier": game["barrier"],
    }
    if legal_moves:
        value["legal_moves"] = [m.uci() for m in board.legal_moves]
    return value


def apply_action(
    game,
    entry,
    action,
    received_at,
    invalid_limit,
    evidence_error=None,
    received_version=None,
    received_side=None,
):
    colour = "white" if entry == game["white"] else "black" if entry == game["black"] else None
    if colour is None:
        raise PermissionError("Entry is not in this attempt")
    aid = action.get("action_id")
    valid_id = isinstance(aid, str) and 1 <= len(aid) <= 128
    key = f"{entry}:{aid}" if valid_id else None
    fingerprint = digest(action) if valid_id else None
    previous = game["actions"].get(key) if valid_id else None
    if previous:
        if previous["digest"] != fingerprint:
            return {
                "accepted": False,
                "reason": "action_id_reused",
                "position_version": game["version"],
            }
        return previous["response"]

    response = {"accepted": False, "position_version": game["version"]}
    if action.get("game_id") != game["id"] or action.get("attempt_id") != game["attempt_id"]:
        response["reason"] = "wrong_attempt"
    elif game["status"] != "running":
        response["reason"] = game["status"]
    elif received_version is not None and action.get("position_version") != received_version:
        response["reason"] = "stale_at_receipt"
    elif received_side is not None and received_side != colour:
        response["reason"] = "not_your_turn_at_receipt"
    elif action.get("position_version") != game["version"]:
        response["reason"] = "stale_position"
    elif side(board_of(game)) != colour:
        response["reason"] = "not_your_turn"
    elif received_at < game["anchor"]:
        response["reason"] = "before_turn_boundary"
    elif tick(game, received_at):
        response["reason"] = "timeout"
    elif not valid_id:
        response = invalid_action(game, colour, "invalid_action_id", received_at, invalid_limit)
    elif action.get("action") == "resign":
        game["remaining"] = balances(game, received_at)
        win(game, "black" if colour == "white" else "white", "resignation")
        response.update(accepted=True, reason="resignation")
    elif action.get("action") != "move":
        response = invalid_action(game, colour, "unsupported_action", received_at, invalid_limit)
    else:
        board = board_of(game)
        try:
            move = chess.Move.from_uci(action.get("uci", ""))
            if move not in board.legal_moves:
                raise ValueError("Illegal")
        except (ValueError, TypeError, AttributeError):
            response = invalid_action(game, colour, "illegal_move", received_at, invalid_limit)
        else:
            if evidence_error:
                response = invalid_action(game, colour, evidence_error, received_at, invalid_limit)
            else:
                before = balances(game, received_at)
                charged = game.get("turn_charge_before_pause", 0) + max(
                    0, received_at - game["anchor"]
                )
                after = dict(before)
                after[colour] += game["clock"]["increment"]
                game["remaining"] = after
                game["anchor"] = received_at
                game["turn_charge_before_pause"] = 0
                game["moves"].append(move.uci())
                game["version"] += 1
                game["move_log"].append(
                    {
                        "uci": move.uci(),
                        "received_at": received_at,
                        "entry": entry,
                        "action_id": aid,
                        "before": before,
                        "after": after,
                        "increment": game["clock"]["increment"],
                        "chargeable_seconds": charged,
                        "evidence": action.get("evidence"),
                    }
                )
                board.push(move)
                adjudicate(game, board)
                response.update(
                    accepted=True, reason="legal_move", position_version=game["version"]
                )
    response.update(status=game["status"], result=game["result"])
    if valid_id:
        game["actions"][key] = {"digest": fingerprint, "response": response}
    return response


def invalid_action(game, colour, reason, now, invalid_limit):
    if game["status"] == "running" and side(board_of(game)) == colour and not tick(game, now):
        game["invalid"][colour] += 1
        if game["invalid"][colour] >= invalid_limit:
            game["remaining"] = balances(game, now)
            win(game, "black" if colour == "white" else "white", "invalid_attempt_limit")
    return {
        "accepted": False,
        "reason": reason,
        "position_version": game["version"],
        "status": game["status"],
        "result": game["result"],
        "invalid_attempts": game["invalid"][colour],
    }


def suspend(game, now, reason):
    if game["status"] != "running":
        raise ValueError("Only a running game can be suspended")
    if tick(game, now):
        return
    game["turn_charge_before_pause"] = game.get("turn_charge_before_pause", 0) + max(
        0, now - game["anchor"]
    )
    game["remaining"] = balances(game, now)
    game["status"] = "suspended"
    game["barrier"] += 1
    game["suspensions"].append({"id": uid("pause"), "at": now, "reason": reason, "resume": None})


def resume(game, now):
    if game["status"] != "suspended":
        raise ValueError("Game is not suspended")
    game["status"] = "running"
    game["anchor"] = now
    game["suspensions"][-1]["resume"] = now


def pgn(game):
    replay = chess.pgn.Game.from_board(board_of(game))
    replay.headers.update(
        Event="Triad Tactics",
        White=game["white"],
        Black=game["black"],
        Result=game["result"] or "*",
        Termination=game["reason"] or "unterminated",
        GameId=game["id"],
        AttemptId=game["attempt_id"],
    )
    return str(replay)
