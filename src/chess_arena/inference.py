"""Entry-bound inference, team-fair admission and auditable move decoding.

Concurrent compatible requests are delivered to vLLM's continuous batcher. Different
base groups have separate serving endpoints. No participant model selector reaches
the backend. Mock, Ollama and llama.cpp are development backends only.
"""

import asyncio
import json
import logging
import re
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chess
import httpx
from pydantic import Field

from . import game
from .config import Strict
from .store import uid


class Message(Strict):
    role: str
    content: str = Field(max_length=65536)


class PromptLimitError(ValueError):
    """Participant input is too large; this is not an organizer outage."""


class Request(Strict):
    game_id: str
    attempt_id: str
    position_version: int = Field(ge=0)
    messages: list[Message] = Field(min_length=1, max_length=64)
    max_tokens: int = Field(default=64, gt=0)
    temperature: float = Field(default=0, ge=0, le=2)
    top_p: float = Field(default=1, gt=0, le=1)
    stop: list[str] = Field(default_factory=list, max_length=8)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    target_fen: str | None = None
    decoding: str = "uci"
    candidates: list[str] = Field(default_factory=list, max_length=256)
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None


def final_answer(content):
    """Exclude reasoning blocks and K2 closing tags left by the serving parser."""
    text = content.strip()
    tag = r"(?:ifm\|think(?:_fast(?:er)?)?|think)"
    while opening := re.search(r"<(" + tag + r")>", text):
        closing_tag = f"</{opening.group(1)}>"
        end = text.find(closing_tag, opening.end())
        if end < 0:
            return ""
        text = text[: opening.start()] + " " + text[end + len(closing_tag) :]
    # The opening tag can be part of the template's assistant prefill, absent
    # from the response. Everything through its closing tag is reasoning.
    closings = list(re.finditer(r"</" + tag + r">", text))
    if closings:
        text = text[closings[-1].end() :]
    return text.strip()


def llama_reasoning_controls(effort=None):
    effort = effort or "none"
    return {
        "reasoning_effort": effort,
        "chat_template_kwargs": {"enable_thinking": effort != "none"},
    }


def decode_move(content, mode="uci", candidates=None, target_fen=None):
    """Decode one UCI/SAN move, JSON UCI field, or recorded candidate index."""
    text = final_answer(content)
    if mode == "candidate_index":
        try:
            index = int(text)
            return candidates[index] if 0 <= index < len(candidates) else None
        except (ValueError, TypeError):
            return None
    try:
        value = json.loads(text)
        if isinstance(value, dict) and isinstance(value.get("uci"), str):
            text = value["uci"]
    except ValueError:
        pass
    tokens = re.findall(r"(?<![a-z0-9])([a-h][1-8][a-h][1-8][qrbn]?)(?![a-z0-9])", text)
    if len(tokens) == 1:
        return tokens[0]
    if tokens or target_fen is None:
        return None
    # Some instruction-tuned models return standard algebraic notation (e.g.
    # "e4") despite a UCI request. Accept only a complete SAN token that the
    # current board can parse; never guess from prose or substitute a move.
    try:
        return chess.Board(target_fen).parse_san(text).uci()
    except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError):
        return None


@dataclass
class GenerationResult:
    output: str
    usage: dict
    finish_reason: str
    reasoning_content: str | None = None

    def __iter__(self):
        # Preserve the three-value interface used by development backends.
        return iter((self.output, self.usage, self.finish_reason))


def selection_diagnostics(output, request, finish_reason, target_fen):
    selected = decode_move(output, request["decoding"], request["candidates"], target_fen)
    text = final_answer(output)
    reason = "valid_selection"
    selection_format = "candidate_index" if request["decoding"] == "candidate_index" else "uci"
    if selected is not None and request["decoding"] == "uci":
        tokens = re.findall(r"(?<![a-z0-9])([a-h][1-8][a-h][1-8][qrbn]?)(?![a-z0-9])", text)
        if not tokens:
            selection_format = "san"
            reason = "valid_san_selection"
    if selected is None:
        if finish_reason == "length":
            reason = "token_limit_without_selection"
        elif not output.strip():
            reason = "empty_output"
        elif not text:
            reason = "missing_final_answer"
        elif request["decoding"] == "candidate_index":
            try:
                index = int(text)
            except ValueError:
                reason = "malformed_candidate_index"
            else:
                reason = "candidate_index_out_of_range" if not 0 <= index < len(request["candidates"]) else "malformed_candidate_index"
        else:
            tokens = re.findall(r"(?<![a-z0-9])([a-h][1-8][a-h][1-8][qrbn]?)(?![a-z0-9])", text)
            reason = "ambiguous_uci" if len(tokens) > 1 else "malformed_uci"
    else:
        try:
            legal = chess.Move.from_uci(selected) in chess.Board(target_fen).legal_moves
        except ValueError:
            legal = False
        if not legal:
            reason = "illegal_selection"
    return {
        "selected_move": selected,
        "selection_format": selection_format,
        "selection_status": "valid" if reason in ("valid_selection", "valid_san_selection") else "invalid",
        "selection_reason": reason,
        "output_truncated": finish_reason == "length",
    }


class Gateway:
    def __init__(self, arena):
        self.arena = arena
        self.queues = OrderedDict()
        self.outstanding = {}
        self.active = {}
        self.active_models = {}
        self.wake = asyncio.Event()
        self.dispatcher = None
        self.closed = False
        self.on_service_failure = None
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(120, connect=5),
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        )

    async def start(self):
        self.dispatcher = asyncio.create_task(self.dispatch())

    async def close(self):
        self.closed = True
        self.wake.set()
        for request_id in list(self.outstanding.values()):
            await self.cancel(request_id, "gateway_shutdown")
        self.queues.clear()
        if self.dispatcher:
            await self.dispatcher
        await self.client.aclose()

    async def warm(self, entry):
        model = self.arena.settings.models[entry["model_id"]]
        if entry["model"] != model.model_dump():
            raise ValueError("Frozen model registry differs from running registry")
        if model.backend == "mock":
            return
        routing = await self.routing(model, entry.get("adapter"))
        response = await self.client.post(
            model.url.rstrip("/") + "/v1/chat/completions",
            json={
                **routing,
                "messages": [{"role": "user", "content": "Reply OK"}],
                "max_tokens": 1,
                "temperature": 0,
                "stream": False,
                **({"cache_prompt": False, **llama_reasoning_controls()} if model.backend == "llamacpp" else {}),
            },
        )
        response.raise_for_status()

    async def routing(self, model, adapter):
        """Bind adapter IDs from organizer state, never from participant requests.

        llama.cpp has one model alias; adapters are selected per request using
        numeric slots. Always send an explicit list, including [] for base-only
        entries, so server-global adapter defaults cannot leak between teams.
        """
        if model.backend != "llamacpp":
            return {"model": adapter["served_name"] if adapter else model.served_name}
        routing = {"model": model.served_name, "lora": []}
        if not adapter:
            return routing
        registered = model.llama_adapters.get(adapter["served_name"])
        if not registered or registered.source_digest != adapter["digest"]:
            raise ValueError("Entry adapter is not registered on this llama.cpp worker")
        response = await self.client.get(model.url.rstrip("/") + "/lora-adapters")
        response.raise_for_status()
        loaded = response.json()
        if not isinstance(loaded, list):
            raise ValueError("Worker did not report its adapter registry")
        matches = [item for item in loaded if item.get("id") == registered.slot]
        if (
            len(matches) != 1
            or Path(matches[0]["path"]).resolve() != Path(registered.path).resolve()
        ):
            raise ValueError("Worker adapter slot differs from frozen organizer registry")
        routing["lora"] = [{"id": registered.slot, "scale": 1.0}]
        return routing

    def submit(self, token, request: Request):
        if self.closed:
            raise ValueError("Inference gateway is closed")
        settings = self.arena.settings
        if len(request.model_dump_json().encode()) > settings.message_bytes:
            raise ValueError("Inference request exceeds message size")
        if request.max_tokens > settings.output_tokens:
            raise ValueError("Output limit exceeded")
        if request.decoding not in ("uci", "candidate_index"):
            raise ValueError("Unsupported decoding mode")
        if request.decoding == "candidate_index" and not request.candidates:
            raise ValueError("Candidate decoding requires a recorded candidate list")
        if any(m.role not in ("system", "user", "assistant") for m in request.messages):
            raise ValueError("Unsupported message role")
        with self.arena.store.transaction() as tx:
            entry_id, record = self.arena.agent_identity(token, tx)
            if record["id"] != request.game_id or record["attempt_id"] != request.attempt_id:
                raise PermissionError("Inference is bound to another attempt")
            if record["status"] != "running":
                raise ValueError("Inference admission closed for this attempt")
            if record.get("source") == "personal":
                if self.arena.settings.mode != "development":
                    raise PermissionError("Local comparison inference requires development mode")
            else:
                self.arena.check_worker(tx, record, record["worker"])
            if request.position_version != record["version"]:
                raise ValueError("Stale observation")
            key = (record["id"], entry_id)
            if key in self.outstanding:
                raise ValueError("One outstanding inference request per agent")
            entry = tx.get("entry", entry_id)
            if request.reasoning_effort is not None and entry["model"]["backend"] != "llamacpp":
                raise ValueError("Reasoning effort controls require the llama.cpp backend")
            fen = request.target_fen or game.board_of(record).fen()
            board = chess.Board(fen)
            if not board.is_valid():
                raise ValueError("Invalid target position")
            trace = {
                "id": uid("request"),
                "entry": entry_id,
                "team": entry["team_id"],
                "game": record["id"],
                "attempt": record["attempt_id"],
                "version": record["version"],
                "target_fen": board.fen(),
                "barrier": record["barrier"],
                "to_move": entry_id == record[game.side(game.board_of(record))],
                "model_id": entry["model_id"],
                "model": entry["model"],
                "adapter": entry["adapter"],
                "request": request.model_dump(),
                "queued_at": time.time(),
                "queued_mono": self.arena.now(),
                "status": "queued",
            }
            tx.put("inference", trace["id"], trace)
        self.outstanding[key] = trace["id"]
        self.queues.setdefault(trace["team"], deque()).append(trace["id"])
        self.wake.set()
        return trace["id"]

    async def dispatch(self):
        while not self.closed:
            await self.wake.wait()
            self.wake.clear()
            skipped = 0
            while self.queues and len(self.active) < self.arena.settings.active_sequences:
                team, queue = self.queues.popitem(last=False)
                request_id = queue[0]
                with self.arena.store.transaction() as tx:
                    trace = tx.get("inference", request_id)
                if trace["status"] == "cancelled":
                    queue.popleft()
                    if queue:
                        self.queues[team] = queue
                    self.release_outstanding(trace)
                    skipped = 0
                    continue
                model_id = trace["model_id"]
                limit = self.arena.settings.models[model_id].max_sequences
                if limit and sum(mid == model_id for mid in self.active_models.values()) >= limit:
                    self.queues[team] = queue
                    skipped += 1
                    if skipped >= len(self.queues):
                        break  # Wake when a worker completes; do not spin on full bases.
                    continue
                skipped = 0
                queue.popleft()
                if queue:
                    self.queues[team] = queue
                self.active_models[request_id] = model_id
                self.active[request_id] = asyncio.create_task(self.execute(request_id))

    def release_outstanding(self, trace):
        key = (trace["game"], trace["entry"])
        if self.outstanding.get(key) == trace["id"]:
            self.outstanding.pop(key)

    async def execute(self, request_id):
        started = self.arena.now()
        with self.arena.store.transaction() as tx:
            trace = tx.get("inference", request_id)
            record = tx.get("game", trace["game"])
            if record["status"] != "running" or record["barrier"] != trace["barrier"]:
                trace.update(status="cancelled", reason="attempt_closed")
            else:
                trace.update(
                    status="running",
                    started_at=time.time(),
                    queue_seconds=max(0, started - trace["queued_mono"]),
                )
            tx.put("inference", request_id, trace)
        try:
            if trace["status"] == "cancelled":
                return
            result = await self.generate(trace)
            output, usage, reason = result
            with self.arena.store.transaction() as tx:
                current = tx.get("inference", request_id)
                record = tx.get("game", trace["game"])
                if (
                    current["status"] == "cancelled"
                    or record["status"] != "running"
                    or record["barrier"] != trace["barrier"]
                ):
                    current.update(status="cancelled", reason="barrier_or_game_end")
                else:
                    current.update(
                        status="completed",
                        output=output,
                        usage=usage,
                        finish_reason=reason,
                        reasoning_content=result.reasoning_content if isinstance(result, GenerationResult) else None,
                        **selection_diagnostics(output, trace["request"], reason, trace["target_fen"]),
                    )
                    if current["selection_status"] == "invalid":
                        logging.getLogger(__name__).error(
                            "Invalid model selection request=%s game=%s model=%s reason=%s",
                            request_id, trace["game"], trace["model_id"], current["selection_reason"],
                        )
                current.update(
                    completed_at=time.time(), execution_seconds=max(0, self.arena.now() - started)
                )
                tx.put("inference", request_id, current)
        except asyncio.CancelledError:
            with self.arena.store.transaction() as tx:
                current = tx.get("inference", request_id)
                current.update(
                    status="cancelled",
                    reason=current.get("reason", "cancelled"),
                    execution_seconds=max(0, self.arena.now() - started),
                )
                tx.put("inference", request_id, current)
        except Exception as exc:
            logging.getLogger(__name__).exception("Inference failure request=%s game=%s model=%s", request_id, trace["game"], trace["model_id"])
            # No base-model fallback on adapter/backend failure. No upstream error body is leaked.
            with self.arena.store.transaction() as tx:
                current = tx.get("inference", request_id)
                if current["status"] != "cancelled":
                    current.update(
                        status="failed",
                        reason=type(exc).__name__,
                        error_detail=str(exc) if isinstance(exc, httpx.TransportError) else None,
                        failure_kind="invalid_input"
                        if isinstance(exc, PromptLimitError)
                        else "organizer_service",
                        execution_seconds=max(0, self.arena.now() - started),
                    )
                    tx.append(
                        "inference_failed",
                        trace["game"],
                        {"request": request_id, "reason": type(exc).__name__},
                    )
                tx.put("inference", request_id, current)
            if not isinstance(exc, PromptLimitError) and self.on_service_failure:
                self.on_service_failure(trace["game"])
        finally:
            self.release_outstanding(trace)
            self.active.pop(request_id, None)
            self.active_models.pop(request_id, None)
            self.wake.set()

    async def generate(self, trace):
        model = self.arena.settings.models[trace["model_id"]]
        if trace["model"] != model.model_dump():
            raise ValueError("Frozen registry mismatch")
        request = trace["request"]
        messages = request["messages"]
        reasoning = (
            llama_reasoning_controls(request.get("reasoning_effort"))
            if model.backend == "llamacpp"
            else {}
        )
        if model.backend == "mock":
            prompt_count = sum(len(m["content"].split()) for m in messages)
            if (
                prompt_count > self.arena.settings.prompt_tokens
                or prompt_count + request["max_tokens"] > model.context_tokens
            ):
                raise PromptLimitError("Prompt/context limit exceeded")
            await asyncio.sleep(0.01)
            board = chess.Board(trace["target_fen"])
            # Development model output; the controller never substitutes a move.
            moves = sorted(m.uci() for m in board.legal_moves)
            if request["decoding"] == "candidate_index":
                output = "0"
            else:
                output = moves[0] if moves else "resign"
            return (
                output,
                {
                    "prompt_tokens": sum(len(m["content"].split()) for m in messages),
                    "completion_tokens": 1,
                    "estimated": True,
                },
                "stop",
            )
        routing = await self.routing(model, trace["adapter"])
        if model.backend == "vllm":
            tokens = await self.client.post(
                model.url.rstrip("/") + "/tokenize",
                json={**routing, "messages": messages, "add_generation_prompt": True},
            )
            tokens.raise_for_status()
            prompt_count = tokens.json()["count"]
        elif model.backend == "llamacpp":
            template = await self.client.post(
                model.url.rstrip("/") + "/apply-template",
                json={"messages": messages, **reasoning},
            )
            template.raise_for_status()
            tokens = await self.client.post(
                model.url.rstrip("/") + "/tokenize",
                json={"content": template.json()["prompt"], "parse_special": True},
            )
            tokens.raise_for_status()
            prompt_count = len(tokens.json()["tokens"])
        else:
            # Conservative byte bound for local development; official serving uses tokenizer counts.
            prompt_count = sum(len(m["content"].encode()) for m in messages) + len(messages) * 16
        if (
            prompt_count > self.arena.settings.prompt_tokens
            or prompt_count + request["max_tokens"] > model.context_tokens
        ):
            raise PromptLimitError("Prompt/context limit exceeded")
        body = {
            **routing,
            "messages": messages,
            "max_tokens": request["max_tokens"],
            "temperature": request["temperature"],
            "top_p": request["top_p"],
            "stream": False,
            **({"cache_prompt": False} if model.backend == "llamacpp" else {}),
            **reasoning,
        }
        if request["stop"]:
            body["stop"] = request["stop"]
        if request["seed"] is not None:
            body["seed"] = request["seed"]
        if model.backend == "ollama":
            # Explicitly disable local thinking for the compact move-only development harness.
            body["think"] = False
        response = await self.client.post(model.url.rstrip("/") + "/v1/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        usage = data["usage"]
        if not all(k in usage for k in ("prompt_tokens", "completion_tokens")):
            raise ValueError("Backend did not report authoritative usage")
        message = choice["message"]
        reasoning_content = message.get("reasoning_content", message.get("reasoning"))
        if reasoning_content is not None and not isinstance(reasoning_content, str):
            raise ValueError("Backend reasoning content must be text")
        return GenerationResult(message["content"] or "", usage, choice["finish_reason"], reasoning_content)

    async def cancel(self, request_id, reason="participant_cancelled"):
        with self.arena.store.transaction() as tx:
            trace = tx.get("inference", request_id)
            if trace["status"] not in ("queued", "running"):
                return
            trace.update(status="cancelled", reason=reason)
            tx.put("inference", request_id, trace)
        task = self.active.get(request_id)
        if task:
            task.cancel()
            try:
                # A task cancelled before its first instruction never enters execute's
                # try/finally. Gather consumes the child cancellation, not our caller's.
                await asyncio.gather(task, return_exceptions=True)
            finally:
                if task.done():
                    self.release_outstanding(trace)
                    self.active.pop(request_id, None)
                    self.active_models.pop(request_id, None)
                    self.wake.set()
        else:
            self.release_outstanding(trace)
        self.wake.set()

    async def cancel_game(self, game_id, reason):
        with self.arena.store.transaction() as tx:
            ids = [
                t["id"]
                for t in tx.all("inference")
                if t["game"] == game_id and t["status"] in ("queued", "running")
            ]
        for request_id in ids:
            await self.cancel(request_id, reason)

    def read(self, token, request_id):
        with self.arena.store.transaction() as tx:
            entry, record = self.arena.agent_identity(token, tx)
            trace = tx.get("inference", request_id)
            if trace["entry"] != entry or trace["game"] != record["id"]:
                raise PermissionError("Inference output is private to its owner")
        return {k: v for k, v in trace.items() if k not in ("request", "model", "adapter", "team")}
