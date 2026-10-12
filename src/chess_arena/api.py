"""Authenticated operator/team HTTP APIs and a separate inference-only socket app."""

import asyncio
import contextlib
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header
from fastapi import Request as HTTPRequest
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from . import game
from .config import Settings, Strict
from .inference import Gateway, Request
from .runner import Runner
from .service import Arena
from .store import Store


class TeamInput(Strict):
    name: str = Field(min_length=1, max_length=100)


class DemoInput(Strict):
    team_id: str
    model_id: str = "dev-mock"


class TournamentInput(Strict):
    entries: list[str] = Field(min_length=2, max_length=256)
    seed: int
    kind: Literal["practice", "final"] = "final"
    official: bool = False


class ReasonInput(Strict):
    reason: str = Field(min_length=1, max_length=1000)


class CapacityInput(Strict):
    active_matches: int = Field(ge=1)
    reason: str = Field(default="Operator capacity adjustment", min_length=1, max_length=1000)


class ActionInput(Strict):
    type: Literal["action"] = "action"
    game_id: str
    attempt_id: str
    position_version: int = Field(ge=0)
    action_id: str = Field(min_length=1, max_length=128)
    action: Literal["move", "resign"]
    uci: str | None = None
    evidence: dict[str, str] | None = None


def bearer(authorization: Annotated[str | None, Header()] = None):
    if not authorization or not authorization.startswith("Bearer "):
        raise PermissionError("A bearer credential is required")
    return authorization[7:]


class BodyLimit:
    """Bound actual streamed request bytes, even without Content-Length."""

    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        received, chunks = 0, []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            received += len(message.get("body", b""))
            if received > self.limit:
                response = JSONResponse({"detail": "Request exceeds message size"}, status_code=413)
                return await response(scope, receive, send)
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)


def install_errors(app):
    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Retain rejection reasons without logging tokens or participant input values.
        reasons = [{"location": str(error["loc"])[:256], "type": error["type"], "message": error["msg"][:256]} for error in exc.errors()[:32]]
        logging.getLogger(__name__).error("API rejected %s %s status=422 reasons=%s", request.method, request.url.path, reasons)
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        logging.getLogger(__name__).error("API rejected %s %s status=409 reason=%s", request.method, request.url.path, str(exc))
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(PermissionError)
    async def permission_error(request, exc):
        logging.getLogger(__name__).error("API rejected %s %s status=403 reason=%s", request.method, request.url.path, str(exc))
        return JSONResponse({"detail": str(exc)}, status_code=403)


def inference_routes(app, arena, gateway):
    @app.post("/v1/inference", status_code=202)
    async def infer(body: Request, token: str = Depends(bearer)):
        return {"request_id": gateway.submit(token, body)}

    @app.get("/v1/inference/{request_id}")
    async def inference_read(request_id: str, token: str = Depends(bearer)):
        return gateway.read(token, request_id)

    @app.delete("/v1/inference/{request_id}")
    async def inference_cancel(request_id: str, token: str = Depends(bearer)):
        gateway.read(token, request_id)
        await gateway.cancel(request_id)
        return {"status": "cancelled"}


def gateway_app(arena, gateway):
    app = FastAPI(title="Entry inference gateway", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(BodyLimit, limit=arena.settings.message_bytes)
    install_errors(app)
    inference_routes(app, arena, gateway)
    return app


def create_app(settings=None, operator_token=None, store=None, start_workers=True, comparison=None):
    settings = settings or Settings.load(os.environ.get("CHESS_CONFIG"))
    if comparison and (settings.mode != "development" or not start_workers):
        raise ValueError("Comparisons require development mode and the local gateway worker")
    operator_token = operator_token or os.environ.get("CHESS_OPERATOR_TOKEN")
    if not operator_token:
        raise ValueError("Set CHESS_OPERATOR_TOKEN or use chess-arena serve")
    store = store or Store(settings.database_url)
    arena = Arena(settings, store)
    gateway = Gateway(arena)
    runner = Runner(arena, gateway)

    async def maintain():
        while True:
            arena.tick(
                skip={gid for gid, active in runner.running.items() if active.has_timely_action()}
            )
            arena.expire_leases()
            with store.transaction() as tx:
                closed = [
                    g["id"]
                    for g in tx.all("game")
                    if g["status"] in ("ended", "invalid", "suspended")
                ]
            for game_id in closed:
                await gateway.cancel_game(game_id, "admission_closed")
            await asyncio.sleep(0.05)

    @asynccontextmanager
    async def lifespan(app):
        store.acquire_controller()
        task = comparison_task = None
        try:
            arena.recover()
            await gateway.start()
            if start_workers:
                await runner.start()
            task = asyncio.create_task(maintain())
            if comparison:
                from .comparison import run_comparison
                from .evaluation import run_evaluation

                options = {k: v for k, v in comparison.items() if k != "batch"}
                operation = run_evaluation if comparison.get("batch") else run_comparison
                comparison_task = asyncio.create_task(operation(app, **options))
                app.state.comparison_task = comparison_task
            yield
        finally:
            try:
                if comparison_task:
                    comparison_task.cancel()
                    await asyncio.gather(comparison_task, return_exceptions=True)
                if task:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                await runner.close()
                await gateway.close()
            finally:
                store.release_controller()

    app = FastAPI(title="Triad Tactics Chess Arena", version="1.0", lifespan=lifespan)
    app.state.arena, app.state.gateway, app.state.runner = arena, gateway, runner
    app.add_middleware(BodyLimit, limit=settings.message_bytes)
    install_errors(app)

    def operator(token: Annotated[str, Depends(bearer)]):
        if not secrets.compare_digest(token, operator_token):
            raise PermissionError("Operator credential required")
        return "operator"

    def team(token: Annotated[str, Depends(bearer)]):
        return arena.authenticate_team(token)

    @app.get("/health")
    async def health():
        return {"status": "ok", "mode": settings.mode, "protocol": "chess.v1"}

    @app.get("/v1/operator/state", dependencies=[Depends(operator)])
    async def state():
        with store.transaction() as tx:
            teams = [{k: v for k, v in t.items() if k != "token_hash"} for t in tx.all("team")]
            tournaments = tx.all("tournament")
            entries = tx.all("entry")
            games = [
                {
                    "id": g["id"],
                    "source": g.get("source", "hosted"),
                    "practice": g.get("practice"),
                    "tournament_id": g.get("tournament_id"),
                    "phase": g.get("phase"),
                    **game.observe(g, arena.now()),
                }
                for g in tx.all("game")
            ]
            traces = tx.all("inference")
            submissions = tx.all("submission")
            capacity = tx.get("meta", "capacity", False)
            evaluation = tx.get("meta", "evaluation", False)
        return {
            "teams": teams,
            "evaluation": evaluation,
            "entries": entries,
            "tournaments": tournaments,
            "games": games,
            "submissions": submissions,
            "inference": {
                "queued": sum(t["status"] == "queued" for t in traces),
                "running": sum(t["status"] == "running" for t in traces),
                "completed": sum(t["status"] == "completed" for t in traces),
            },
            "release": {
                "ready": not settings.release_errors(),
                "errors": settings.release_errors(),
                "mode": settings.mode,
                "config_digest": settings.digest,
            },
            "capacity": {
                "matches": min(capacity["active_matches"], settings.active_matches)
                if capacity
                else settings.active_matches,
                "maximum_matches": settings.active_matches,
                "sequences": settings.active_sequences,
            },
            "models": {k: m.model_dump() for k, m in settings.models.items()},
        }

    @app.post("/v1/operator/capacity", dependencies=[Depends(operator)])
    async def capacity(body: CapacityInput):
        return arena.set_capacity(body.active_matches, body.reason)

    @app.get("/v1/operator/teams/{team_id}/report", dependencies=[Depends(operator)])
    async def team_report(team_id: str):
        return arena.report(team_id)

    @app.get("/v1/operator/tournaments/{tournament_id}/export", dependencies=[Depends(operator)])
    async def export(tournament_id: str):
        with store.transaction() as tx:
            tree = tx.get("tournament", tournament_id)
            games = [g for g in tx.all("game") if g.get("tournament_id") == tournament_id]
            ids = {g["id"] for g in games}
            traces = [trace for trace in tx.all("inference") if trace["game"] in ids]
            events = [
                event
                for event in tx.audit()
                if event["target"] == tournament_id or event["target"] in ids
            ]
        return {
            "tournament": tree,
            "games": games,
            "inference": traces,
            "events": events,
            "pgns": {g["id"]: game.pgn(g) for g in games},
        }

    @app.post("/v1/operator/teams", dependencies=[Depends(operator)])
    async def add_team(body: TeamInput):
        return arena.create_team(body.name)

    @app.post("/v1/operator/teams/{team_id}/rotate", dependencies=[Depends(operator)])
    async def rotate(team_id: str):
        return {"token": arena.rotate_team(team_id)}

    @app.post("/v1/operator/demo-entries", dependencies=[Depends(operator)])
    async def add_demo(body: DemoInput):
        return arena.demo_entry(body.team_id, body.model_id)

    @app.post("/v1/operator/tournaments", dependencies=[Depends(operator)])
    async def add_tournament(body: TournamentInput):
        return arena.create_tournament(body.entries, body.seed, body.kind, body.official)

    @app.post("/v1/operator/tournaments/{tournament_id}/run", dependencies=[Depends(operator)])
    async def run(tournament_id: str):
        with store.transaction() as tx:
            tx.get("tournament", tournament_id)
        if not start_workers:
            raise ValueError("Harness workers are disabled")
        runner.run_tournament(tournament_id)
        return {"status": "started"}

    @app.post(
        "/v1/operator/tournaments/{tournament_id}/matches/{match_id}/retry",
        dependencies=[Depends(operator)],
    )
    async def retry(tournament_id: str, match_id: str, body: ReasonInput):
        arena.release_hold(tournament_id, match_id, body.reason)
        runner.run_tournament(tournament_id)
        return {"status": "ready"}

    @app.post("/v1/operator/games/{game_id}/suspend", dependencies=[Depends(operator)])
    async def pause(game_id: str, body: ReasonInput):
        if game_id not in runner.running:
            raise ValueError("No live harness pair for this game")
        await runner.running[game_id].pause(body.reason)
        return {"status": arena.get_game(game_id)["status"]}

    @app.post("/v1/operator/games/{game_id}/resume", dependencies=[Depends(operator)])
    async def resume(game_id: str):
        if game_id not in runner.running:
            raise ValueError("Private harness state is unavailable; hold/replay is required")
        await runner.running[game_id].resume()
        return {"status": "running"}

    @app.post("/v1/operator/games/{game_id}/invalidate", dependencies=[Depends(operator)])
    async def invalidate(game_id: str, body: ReasonInput):
        arena.invalidate(game_id, body.reason)
        await gateway.cancel_game(game_id, "operator_invalidated")
        return {"status": "invalid"}

    @app.get("/v1/operator/audit", dependencies=[Depends(operator)])
    async def audit(target: str | None = None):
        with store.transaction() as tx:
            return tx.audit(target)

    @app.get("/v1/operator/games/{game_id}/pgn", dependencies=[Depends(operator)])
    async def operator_pgn(game_id: str):
        return PlainTextResponse(
            game.pgn(arena.get_game(game_id)), media_type="application/x-chess-pgn"
        )

    @app.get("/v1/teams/me/report")
    async def report(team_id: Annotated[str, Depends(team)]):
        return arena.report(team_id)

    @app.get("/v1/teams/me/games/{game_id}/pgn")
    async def team_pgn(game_id: str, team_id: Annotated[str, Depends(team)]):
        record = arena.get_game(game_id)
        with store.transaction() as tx:
            entries = {e["id"] for e in tx.all("entry") if e["team_id"] == team_id}
        if not entries.intersection((record["white"], record["black"])):
            raise PermissionError("Replay does not belong to your team")
        return PlainTextResponse(game.pgn(record), media_type="application/x-chess-pgn")

    inference_routes(app, arena, gateway)  # Same scoped API for trusted local development clients.
    static = Path(__file__).parent / "static"
    app.mount("/assets", StaticFiles(directory=static), name="assets")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(static / "index.html")

    @app.middleware("http")
    async def headers(request: HTTPRequest, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
        )
        return response

    return app
