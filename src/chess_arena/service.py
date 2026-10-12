"""Control plane: immutable entries, leases, game transitions and atomic advancement."""

import secrets
import time

from . import bracket, game
from .config import Settings
from .store import Store, token_hash, uid


class Arena:
    def __init__(self, settings: Settings, store: Store, monotonic=time.monotonic):
        self.settings, self.store, self.now = settings, store, monotonic
        self.boot_id = uid("boot")

    def recover(self):
        """Private harness memory cannot be reconstructed: hold, never resume silently."""
        with self.store.transaction() as tx:
            for record in tx.all("game"):
                if (
                    record["status"] in ("preparing", "running", "suspended")
                    and record["boot_id"] != self.boot_id
                ):
                    record.update(status="invalid", reason="control_plane_restart")
                    tx.put("game", record["id"], record)
                    tx.append("attempt_invalidated", record["id"], {"reason": record["reason"]})
                    if record.get("tournament_id"):
                        tree = tx.get("tournament", record["tournament_id"])
                        match = self.match(tree, record["match_id"])
                        match.update(status="held", lease=None)
                        tx.put("tournament", tree["id"], tree)
            for trace in tx.all("inference"):
                if trace["status"] in ("queued", "running"):
                    trace.update(status="cancelled", reason="control_plane_restart")
                    tx.put("inference", trace["id"], trace)

    def create_team(self, name):
        if not name.strip() or len(name) > 100:
            raise ValueError("Team name must contain 1–100 characters")
        token = secrets.token_urlsafe(32)
        team = {
            "id": uid("team"),
            "name": name,
            "token_hash": token_hash(token),
            "created_at": time.time(),
        }
        with self.store.transaction() as tx:
            tx.put("team", team["id"], team)
            tx.append("team_created", team["id"], {"name": name}, actor="operator")
        return {"id": team["id"], "name": name, "token": token}

    def authenticate_team(self, token):
        with self.store.transaction() as tx:
            found = next((t for t in tx.all("team") if t["token_hash"] == token_hash(token)), None)
        if not found:
            raise PermissionError("Invalid team credential")
        return found["id"]

    def rotate_team(self, team_id):
        token = secrets.token_urlsafe(32)
        with self.store.transaction() as tx:
            team = tx.get("team", team_id)
            team["token_hash"] = token_hash(token)
            tx.put("team", team_id, team)
            tx.append("credential_rotated", team_id, {}, actor="operator")
        return token

    def demo_entry(self, team_id, model="dev-mock", harness="mock"):
        if self.settings.mode != "development":
            raise ValueError("Demo entries are available only in development")
        if model not in self.settings.models:
            raise ValueError("Unknown model")
        with self.store.transaction() as tx:
            tx.get("team", team_id)
            entry = {
                "id": uid("entry"),
                "team_id": team_id,
                "model_id": model,
                "model": self.settings.models[model].model_dump(),
                "adapter": None,
                "image_digest": "development-process",
                "source_commit": "development",
                "config_digest": self.settings.digest,
                "protocol": "chess.v1",
                "ruleset": self.settings.ruleset,
                "status": "valid",
                "harness": harness,
                "development": True,
            }
            tx.put("entry", entry["id"], entry)
        return entry

    def create_tournament(self, entry_ids, seed, kind="final", official=False):
        if kind not in ("practice", "final"):
            raise ValueError("Tournament kind must be practice or final")
        if self.settings.mode == "official":
            official = True
        if official:
            errors = self.settings.release_errors()
            if errors:
                raise ValueError("Official release blocked: " + "; ".join(errors))
        with self.store.transaction() as tx:
            entries = [tx.get("entry", e) for e in entry_ids]
            if any(e["status"] != "valid" for e in entries):
                raise ValueError("All entries must have passed validation")
            if official and any(
                e.get("development") or e.get("config_digest") != self.settings.digest
                for e in entries
            ):
                raise ValueError(
                    "Official entries must pass validation for this release configuration"
                )
            if len({e["team_id"] for e in entries}) != len(entries):
                raise ValueError("Freeze exactly one entry per team")
            if kind == "practice" and any(t["kind"] == "practice" for t in tx.all("tournament")):
                raise ValueError("Exactly one hosted practice tournament is permitted")
            tree = bracket.create(entry_ids, seed, kind, self.settings.digest)
            tree.update(
                id=uid("tournament"),
                official=official,
                frozen_entries=entries,
                settings=self.settings.snapshot(),
                created_at=time.time(),
            )
            tx.put("tournament", tree["id"], tree)
            tx.append(
                "tournament_created", tree["id"], {"entries": entry_ids, "seed": seed}, "operator"
            )
        return tree

    @staticmethod
    def match(tree, match_id):
        try:
            return next(m for m in tree["matches"] if m["id"] == match_id)
        except StopIteration as exc:
            raise ValueError("Unknown match") from exc

    def claim(self, tournament_id, match_id, worker):
        with self.store.transaction() as tx:
            tree = tx.get("tournament", tournament_id)
            if tree["policy"] != self.settings.digest:
                raise ValueError("Restore the tournament's frozen configuration before execution")
            match = self.match(tree, match_id)
            if match["status"] != "ready":
                raise ValueError("Match is not ready")
            active = [
                m for t in tx.all("tournament") for m in t["matches"] if m["status"] == "active"
            ]
            capacity = tx.get("meta", "capacity", False)
            active_limit = (
                min(capacity["active_matches"], self.settings.active_matches)
                if capacity
                else self.settings.active_matches
            )
            if len(active) >= active_limit:
                raise ValueError("Match capacity exhausted")
            active_teams = {tx.get("entry", e)["team_id"] for m in active for e in m["entrants"]}
            if active_teams.intersection(tx.get("entry", e)["team_id"] for e in match["entrants"]):
                raise ValueError("A team already has an active match")
            colours = bracket.assign_colours(tree, match)
            if match["phase"] == "armageddon" and match.get("replay_phase") != "armageddon":
                colours = {"white": colours["black"], "black": colours["white"]}
            match["generation"] += 1
            match.update(
                status="active",
                lease={"worker": worker, "until": time.time() + self.settings.lease_seconds},
            )
            clock = (
                self.settings.main_clock
                if match["phase"] == "main"
                else self.settings.armageddon_clock
            )
            attempt = game.new_game(
                colours["white"],
                colours["black"],
                clock,
                self.now(),
                boot_id=self.boot_id,
                max_plies=self.settings.max_plies,
            )
            # Readiness and model warm-up occur before start(), so clocks do not charge startup.
            attempt.update(
                status="preparing",
                tournament_id=tournament_id,
                match_id=match_id,
                generation=match["generation"],
                phase=match["phase"],
                require_evidence=True,
                worker=worker,
            )
            match["game_id"] = attempt["id"]
            match["attempts"].append(attempt["id"])
            credentials = {}
            for entry in match["entrants"]:
                token = secrets.token_urlsafe(32)
                credentials[entry] = token
                tx.put(
                    "credential",
                    token_hash(token),
                    {
                        "entry": entry,
                        "game": attempt["id"],
                        "attempt": attempt["attempt_id"],
                        "expires": time.time() + 86400,
                    },
                )
            tx.put("game", attempt["id"], attempt)
            tx.put("tournament", tree["id"], tree)
            tx.append(
                "match_claimed",
                match_id,
                {"game": attempt["id"], "generation": match["generation"]},
                worker,
            )
        return {"game": attempt, "credentials": credentials}

    def set_capacity(self, active_matches, reason="Operator capacity adjustment"):
        if not 1 <= active_matches <= self.settings.active_matches:
            raise ValueError("Choose a match count within the configured/rehearsed capacity")
        with self.store.transaction() as tx:
            previous = tx.get("meta", "capacity", False) or {
                "active_matches": self.settings.active_matches
            }
            current = {"active_matches": active_matches}
            tx.put("meta", "capacity", current)
            tx.append(
                "capacity_changed",
                "scheduler",
                {
                    "previous": previous,
                    "current": current,
                    "reason": reason,
                    "policy": "Existing games finish; only new admissions are limited",
                },
                "operator",
            )
        return current

    def agent_identity(self, token, tx=None):
        if tx is None:
            with self.store.transaction() as current:
                return self.agent_identity(token, current)
        credential = tx.get("credential", token_hash(token), required=False)
        if not credential or credential["expires"] <= time.time():
            raise PermissionError("Invalid or expired attempt credential")
        record = tx.get("game", credential["game"])
        if record["attempt_id"] != credential["attempt"]:
            raise PermissionError("Superseded attempt")
        entry = tx.get("entry", credential["entry"])
        if entry["status"] == "revoked":
            raise PermissionError("Entry revoked")
        return credential["entry"], record

    def start(self, game_id, worker):
        with self.store.transaction() as tx:
            record = tx.get("game", game_id)
            self.check_worker(tx, record, worker)
            if record["status"] != "preparing":
                raise ValueError("Attempt is not preparing")
            record.update(status="running", anchor=self.now())
            game.adjudicate(record, game.board_of(record))
            tx.put("game", game_id, record)
            tx.append("game_started", game_id, {}, worker)

    def check_worker(self, tx, record, worker):
        tree = tx.get("tournament", record["tournament_id"])
        match = self.match(tree, record["match_id"])
        lease = match["lease"]
        if (
            record["generation"] != match["generation"]
            or match["game_id"] != record["id"]
            or not lease
            or lease["worker"] != worker
            or lease["until"] <= time.time()
        ):
            raise ValueError("Worker lease is stale")

    def heartbeat(self, game_id, worker):
        with self.store.transaction() as tx:
            record = tx.get("game", game_id)
            self.check_worker(tx, record, worker)
            tree = tx.get("tournament", record["tournament_id"])
            self.match(tree, record["match_id"])["lease"]["until"] = (
                time.time() + self.settings.lease_seconds
            )
            tx.put("tournament", tree["id"], tree)

    def evidence_error(self, tx, record, entry, action):
        if not record.get("require_evidence") or action.get("action") != "move":
            return None
        evidence = action.get("evidence") or {}
        if not isinstance(evidence, dict) or (
            "request_id" in evidence and not isinstance(evidence["request_id"], str)
        ):
            return "malformed_inference_evidence"
        trace = tx.get("inference", evidence.get("request_id", ""), required=False)
        if not trace or trace["status"] != "completed":
            return "missing_completed_inference"
        if (
            trace["entry"] != entry
            or trace["game"] != record["id"]
            or trace["attempt"] != record["attempt_id"]
            or trace["barrier"] != record["barrier"]
        ):
            return "wrong_inference_identity"
        if trace["target_fen"] != game.board_of(record).fen():
            return "inference_position_mismatch"
        if trace.get("selected_move") != action.get("uci"):
            return "llm_selection_mismatch"
        return None

    def action(
        self, game_id, entry, action, received_at=None, received_version=None, received_side=None
    ):
        received_at = self.now() if received_at is None else received_at
        with self.store.transaction() as tx:
            record = tx.get("game", game_id)
            if record.get("tournament_id") and record["status"] in ("running", "preparing"):
                self.check_worker(tx, record, record["worker"])
            error = self.evidence_error(tx, record, entry, action)
            previous_version = record["version"]
            action_key = f"{entry}:{action.get('action_id')}"
            already_processed = action_key in record["actions"]
            response = game.apply_action(
                record,
                entry,
                action,
                received_at,
                self.settings.invalid_limit,
                error,
                received_version,
                received_side,
            )
            tx.put("game", game_id, record)
            if record["version"] > previous_version:
                tx.append("move_accepted", game_id, record["move_log"][-1], entry)
            elif not response["accepted"] and not already_processed:
                tx.append(
                    "action_rejected",
                    game_id,
                    {
                        "reason": response["reason"],
                        "action_id": action.get("action_id"),
                        "position_version": previous_version,
                    },
                    entry,
                )
            return response

    def get_game(self, game_id):
        with self.store.transaction() as tx:
            record = tx.get("game", game_id)
        return record

    def complete(self, game_id, worker):
        with self.store.transaction() as tx:
            record = tx.get("game", game_id)
            tree = tx.get("tournament", record["tournament_id"])
            match = self.match(tree, record["match_id"])
            if game_id in match.get("accepted_games", []):
                return tree
            self.check_worker(tx, record, worker)
            if record["status"] != "ended":
                raise ValueError("Game must have an authoritative terminal result")
            match.setdefault("accepted_games", []).append(game_id)
            if record["phase"] == "main":
                tree["colour_balance"][record["white"]] += 1
                tree["colour_balance"][record["black"]] -= 1
            if record["result"] == "1/2-1/2" and record["phase"] == "main":
                match.update(phase="armageddon", status="ready", lease=None)
            else:
                winner = record["white"] if record["result"] == "1-0" else record["black"]
                bracket.accept(
                    tree, match["id"], winner, record["generation"], game_id,
                    decisive_colours={"white": record["white"], "black": record["black"]},
                    decisive_phase=record["phase"],
                )
            tx.put("tournament", tree["id"], tree)
            tx.append(
                "game_result_accepted",
                game_id,
                {"result": record["result"], "match": match["id"]},
                worker,
            )
            return tree

    def invalidate(self, game_id, reason, actor="operator"):
        with self.store.transaction() as tx:
            record = tx.get("game", game_id)
            tree = tx.get("tournament", record["tournament_id"])
            match = self.match(tree, record["match_id"])
            if game_id in match.get("accepted_games", []):
                raise ValueError("An accepted result cannot be invalidated implicitly")
            if match.get("game_id") != game_id or match["generation"] != record["generation"]:
                raise ValueError("Cannot invalidate a superseded attempt")
            if record["status"] == "invalid":
                return
            record.update(status="invalid", reason=reason)
            match.update(status="held", lease=None)
            tx.put("game", game_id, record)
            tx.put("tournament", tree["id"], tree)
            tx.append("attempt_invalidated", game_id, {"reason": reason}, actor)

    def release_hold(self, tournament_id, match_id, reason):
        with self.store.transaction() as tx:
            tree = tx.get("tournament", tournament_id)
            match = self.match(tree, match_id)
            if match["status"] != "held":
                raise ValueError("Only held matches can be retried")
            match.update(status="ready", game_id=None)
            tx.put("tournament", tree["id"], tree)
            tx.append(
                "retry_authorized",
                match_id,
                {"reason": reason, "phase": match["phase"]},
                "operator",
            )

    def expire_leases(self):
        with self.store.transaction() as tx:
            expired = [
                m["game_id"]
                for t in tx.all("tournament")
                for m in t["matches"]
                if m["status"] == "active" and m["lease"]["until"] <= time.time()
            ]
        for game_id in expired:
            self.invalidate(game_id, "worker_lease_expired")
        return expired

    def tick(self, skip=()):
        with self.store.transaction() as tx:
            ended = []
            for record in tx.all("game"):
                if record["id"] in skip or record.get("source") == "personal":
                    continue
                if game.tick(record, self.now()):
                    tx.put("game", record["id"], record)
                    ended.append(record["id"])
            return ended

    def report(self, team_id):
        with self.store.transaction() as tx:
            tx.get("team", team_id)
            entries = {e["id"] for e in tx.all("entry") if e["team_id"] == team_id}
            games = [g for g in tx.all("game") if entries.intersection((g["white"], g["black"]))]
            traces = [t for t in tx.all("inference") if t["entry"] in entries]
        return {
            "team_id": team_id,
            "hosted_games": [
                {
                    "id": g["id"],
                    "attempt_id": g["attempt_id"],
                    "source": "hosted",
                    "entry": g["white"] if g["white"] in entries else g["black"],
                    "status": g["status"],
                    "result": g["result"],
                    "reason": g["reason"],
                    "accepted_moves": sum(m["entry"] in entries for m in g["move_log"]),
                    "invalid_moves": g["invalid"]["white" if g["white"] in entries else "black"],
                    "chargeable_seconds": max(
                        0,
                        g["clock"]["white" if g["white"] in entries else "black"]
                        + sum(m["entry"] in entries for m in g["move_log"])
                        * g["clock"]["increment"]
                        - game.balances(g, self.now())[
                            "white" if g["white"] in entries else "black"
                        ],
                    ),
                    "phase": g.get("phase"),
                    "diagnostics": {
                        entry: detail
                        for entry, detail in g.get("harness_diagnostics", {}).items()
                        if entry in entries
                    },
                }
                for g in games
            ],
            "usage": {
                "requests": len(traces),
                "prompt_tokens": sum(t.get("usage", {}).get("prompt_tokens", 0) for t in traces),
                "completion_tokens": sum(
                    t.get("usage", {}).get("completion_tokens", 0) for t in traces
                ),
                "queue_seconds": sum(t.get("queue_seconds", 0) for t in traces),
                "execution_seconds": sum(t.get("execution_seconds", 0) for t in traces),
            },
        }
