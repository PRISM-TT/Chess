"""Entry-bound inference, admission and auditable move decoding.

Dedicated deployment routes by attempt and entry through the private RunPod manager.
Static mock, Ollama, llama.cpp and vLLM workers remain development fixtures. No
participant model selector reaches the backend.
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
from pydantic import Field, model_validator

from . import game
from .config import Strict
from .store import uid

ANSWER_TOKEN_RESERVE = 32


def inference_capabilities(model):
    """Publish controls supported by this entry's serving backend."""
    return {
        "transport": "http-unix",
        "path": "/v1/inference",
        "reasoning_efforts": ["none", "low", "medium", "high"]
        if model["backend"] == "llamacpp" else [],
        "answer_token_reserve": ANSWER_TOKEN_RESERVE,
    }


class ToolFunction(Strict):
    name: str = Field(min_length=1)
    description: str | None = None
    parameters: dict = Field(default_factory=dict)
    strict: bool | None = None


class Tool(Strict):
    type: Literal["function"] = "function"
    function: ToolFunction


class CalledFunction(Strict):
    name: str = Field(min_length=1)
    arguments: str


class ToolCall(Strict):
    id: str = Field(min_length=1)
    type: Literal["function"] = "function"
    function: CalledFunction


class Message(Strict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=65536)
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None

    @model_validator(mode="after")
    def validate_tool_message(self):
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("Tool results require tool_call_id")
        if self.tool_calls is not None and self.role != "assistant":
            raise ValueError("Only assistant messages can contain tool calls")
        if self.tool_call_id is not None and self.role != "tool":
            raise ValueError("Only tool messages can contain tool_call_id")
        if self.content is None and not (self.role == "assistant" and self.tool_calls):
            raise ValueError("Messages require content or assistant tool calls")
        return self


class PromptLimitError(ValueError):
    """Participant input is too large; this is not an organizer outage."""


class Request(Strict):
    game_id: str
    attempt_id: str
    position_version: int = Field(ge=0)
    messages: list[Message] = Field(min_length=1, max_length=64)
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float = Field(default=0, ge=0, le=2)
    top_p: float = Field(default=1, gt=0, le=1)
    stop: list[str] = Field(default_factory=list, max_length=8)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    target_fen: str | None = None
    decoding: str = "text"
    candidates: list[str] = Field(default_factory=list, max_length=256)
    response_format: dict | None = None
    tools: list[Tool] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool | None = None
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    reasoning_budget_tokens: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_response_format(self):
        if self.response_format is not None:
            kind = self.response_format.get("type")
            if kind not in ("text", "json_object", "json_schema"):
                raise ValueError("Unsupported response_format type")
            if kind == "json_schema":
                wrapper = self.response_format.get("json_schema")
                if not isinstance(wrapper, dict) or not isinstance(wrapper.get("schema"), dict):
                    raise ValueError("response_format requires a JSON schema object")
        if isinstance(self.tool_choice, str) and self.tool_choice not in ("auto", "none", "required"):
            raise ValueError("Unsupported tool_choice")
        if isinstance(self.tool_choice, dict):
            function = self.tool_choice.get("function")
            if (self.tool_choice.get("type") != "function" or not isinstance(function, dict)
                    or function.get("name") not in {tool.function.name for tool in self.tools or []}):
                raise ValueError("tool_choice must name a supplied function")
        if self.tool_choice in ("auto", "required") and not self.tools:
            raise ValueError("tool_choice requires tools")
        return self


def final_answer(content):
    """Exclude reasoning blocks and K2 closing tags left by the serving parser."""
    text = content.strip()
    # Gemma 4's thought channel may be left inline by a serving parser.
    while opening := re.search(r"<\|channel>thought\s*", text):
        end = text.find("<channel|>", opening.end())
        if end < 0:
            return ""
        text = text[: opening.start()] + " " + text[end + len("<channel|>") :]
    text = text.strip()
    if text.endswith("<channel|>"):
        text = text[: -len("<channel|>")]
    if "<channel|>" in text:
        text = text.rsplit("<channel|>", 1)[-1]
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


def llama_reasoning_controls(effort=None, budget=-1):
    effort = effort or "none"
    # In the pinned runtime, a zero budget with an open thinking prefill can
    # become inactive before generation. Disable thinking explicitly instead.
    if budget == 0:
        effort = "none"
    return {
        "reasoning_effort": effort,
        "chat_template_kwargs": {"enable_thinking": effort != "none"},
        "reasoning_format": "auto",
        # Turn off the budget sampler as well as the template when thinking is
        # disabled: replaying a closed prefill with budget 0 breaks Nemotron.
        "reasoning_budget_tokens": budget if effort != "none" else -1,
    }


def response_controls(response_format, backend, *, reasoning=False, tools=False):
    """Adapt a participant's format to the backend without imposing a move schema."""
    if response_format is None:
        return {}
    wrapper = response_format.get("json_schema", {})
    schema = wrapper.get("schema", {}) if isinstance(wrapper, dict) else {}
    values = schema.get("enum") if isinstance(schema, dict) else None
    # Generic scalar-enum optimization: preserve JSON literals, including quotes
    # for a singleton string. Tool rounds and unconstrained calls never use it.
    if (backend == "llamacpp" and not reasoning and not tools
            and response_format.get("type") == "json_schema"
            and wrapper.get("strict") is True
            and set(schema) == {"type", "enum"} and isinstance(values, list) and values
            and (schema["type"] == "string" and all(isinstance(v, str) for v in values)
                 or schema["type"] == "integer" and all(type(v) is int for v in values))):
        literals = [json.dumps(value) for value in values]
        return {"grammar": "root ::= " + " | ".join(json.dumps(value) for value in literals)}
    return {"response_format": response_format}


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
    message: dict | None = None

    def __iter__(self):
        # Preserve the three-value interface used by development backends.
        return iter((self.output, self.usage, self.finish_reason))


def selection_diagnostics(output, request, finish_reason, target_fen):
    if request["decoding"] == "text":
        return {
            "selected_move": None, "selection_format": None,
            "selection_status": "not_applicable", "selection_reason": "general_inference",
            "output_truncated": finish_reason == "length",
        }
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
        elif request["candidates"] and selected not in request["candidates"]:
            reason = "selection_outside_candidates"
            selected = None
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
            timeout=httpx.Timeout(None, connect=5),
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        self.remote = None
        if arena.settings.remote_inference:
            from .remote import RemoteClient

            self.remote = RemoteClient(arena.settings)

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
        if self.remote:
            await self.remote.close()

    async def prepare_game(self, record, entries):
        if self.remote:
            return await self.remote.prepare(record, entries)

    async def release_game(self, game_id):
        if self.remote:
            await self.remote.release(game_id)

    async def warm(self, entry):
        # Warm-up is infrastructure preparation, outside the player's clock.
        # Bound routing and generation even though normal inference has no wall-time cap.
        async with asyncio.timeout(self.arena.settings.startup_seconds):
            await self._warm(entry)

    async def warm_for_game(self, entry, game_id):
        if not self.remote:
            return await self.warm(entry)
        async with asyncio.timeout(self.arena.settings.startup_seconds):
            await self._warm_remote(entry, game_id)

    async def _warm_remote(self, entry, game_id):
        await self.remote.call(game_id, entry["id"], uid("warm"), "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 1,
            "temperature": 0, "stream": False, "cache_prompt": False,
            **llama_reasoning_controls(),
        })

    async def _warm(self, entry):
        model = self.arena.settings.models[entry["model_id"]]
        if entry["model"] != model.model_dump():
            raise ValueError("Frozen model registry differs from running registry")
        if model.backend == "mock":
            return
        if self.remote:
            games = [gid for gid, pair in self.remote.games.items() if entry["id"] in pair["workers"]]
            if len(games) != 1:
                raise ValueError("Warm-up requires exactly one dedicated entry worker")
            await self._warm_remote(entry, games[0])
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
        if request.decoding not in ("text", "uci", "candidate_index"):
            raise ValueError("Unsupported decoding mode")
        if request.decoding == "candidate_index" and not request.candidates:
            raise ValueError("Candidate decoding requires a recorded candidate list")
        if request.decoding == "text" and request.candidates:
            raise ValueError("Candidates require move decoding")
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
            if (
                request.reasoning_effort is not None or request.reasoning_budget_tokens is not None
            ) and entry["model"]["backend"] != "llamacpp":
                raise ValueError("Reasoning controls require the llama.cpp backend")
            direct_budget = entry["model"]["backend"] == "llamacpp" and (
                "reasoning_budget_tokens" in request.model_fields_set
            )
            effort = request.reasoning_effort or (
                "high" if direct_budget and request.reasoning_budget_tokens != 0 else "none"
            )
            budget = request.reasoning_budget_tokens
            if budget is not None:
                if effort == "none" and budget:
                    raise ValueError("A positive reasoning budget requires thinking enabled")
            else:
                budget = -1 if effort != "none" else 0
            fen = request.target_fen or game.board_of(record).fen()
            board = chess.Board(fen)
            if not board.is_valid():
                raise ValueError("Invalid target position")
            legal = {move.uci() for move in board.legal_moves}
            if any(candidate not in legal for candidate in request.candidates):
                raise ValueError("Candidate moves must be legal in the target position")
            controls = response_controls(
                request.response_format, entry["model"]["backend"],
                reasoning=effort != "none" and budget != 0, tools=bool(request.tools),
            )
            schema_wrapper = (request.response_format or {}).get("json_schema")
            output_schema = schema_wrapper.get("schema") if isinstance(schema_wrapper, dict) else None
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
                "output_schema": output_schema,
                "generation_constraints": controls,
                "effective_reasoning_effort": "none" if "grammar" in controls or budget == 0 else effort,
                "effective_reasoning_budget_tokens": 0 if "grammar" in controls else budget,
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
                limit = None if self.remote else self.arena.settings.models[model_id].max_sequences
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
                        message=(result.message if isinstance(result, GenerationResult) and result.message
                                 else {"role": "assistant", "content": output}),
                        **selection_diagnostics(
                            "" if isinstance(result, GenerationResult) and result.message and result.message.get("tool_calls") else output,
                            trace["request"], reason, trace["target_fen"],
                        ),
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
                service_failure = current["status"] != "cancelled"
                if service_failure:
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
            if service_failure and not isinstance(exc, PromptLimitError) and self.on_service_failure:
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
        messages = [{k: v for k, v in message.items() if v is not None}
                    for message in request["messages"]]
        tool_controls = {key: request[key] for key in ("tools", "tool_choice", "parallel_tool_calls")
                         if request.get(key) is not None}
        if request.get("tools") is not None:
            tool_controls["tools"] = [Tool.model_validate(tool).model_dump(exclude_none=True)
                                      for tool in request["tools"]]
        reasoning = (
            llama_reasoning_controls(
                trace["effective_reasoning_effort"], trace["effective_reasoning_budget_tokens"]
            )
            if model.backend == "llamacpp"
            else {}
        )
        if model.backend == "mock":
            prompt_count = len(json.dumps({"messages": messages, **tool_controls}).split())
            if (
                prompt_count >= model.context_tokens
                or request["max_tokens"] is not None
                and prompt_count + request["max_tokens"] > model.context_tokens
            ):
                raise PromptLimitError("Prompt/context limit exceeded")
            await asyncio.sleep(0.01)
            if request["decoding"] == "text":
                if request.get("tools") and not any(m["role"] == "tool" for m in messages) and request.get("tool_choice") != "none":
                    message = {"role": "assistant", "content": None, "tool_calls": [{
                        "id": "mock-tool-1", "type": "function", "function": {
                            "name": request["tools"][0]["function"]["name"], "arguments": "{}",
                        },
                    }]}
                    return GenerationResult("", {"prompt_tokens": prompt_count, "completion_tokens": 1, "estimated": True}, "tool_calls", message=message)
                return GenerationResult("Local mock response.", {"prompt_tokens": prompt_count, "completion_tokens": 1, "estimated": True}, "stop")
            board = chess.Board(trace["target_fen"])
            # Development model output; the controller never substitutes a move.
            moves = sorted(m.uci() for m in board.legal_moves)
            if request["decoding"] == "candidate_index":
                output = "0"
            else:
                output = request["candidates"][0] if request["candidates"] else moves[0]
            return (
                output,
                {
                    "prompt_tokens": prompt_count,
                    "completion_tokens": 1,
                    "estimated": True,
                },
                "stop",
            )
        routing = {"model": model.served_name} if self.remote else await self.routing(model, trace["adapter"])

        async def backend_post(path, body):
            if self.remote:
                return await self.remote.call(trace["game"], trace["entry"], trace["id"], path, body)
            response = await self.client.post(model.url.rstrip("/") + path, json=body)
            response.raise_for_status()
            return response.json()

        if model.backend == "vllm":
            tokens = await backend_post("/tokenize", {**routing, "messages": messages, **tool_controls, "add_generation_prompt": True})
            prompt_count = tokens["count"]
        elif model.backend == "llamacpp":
            template = await backend_post("/apply-template", {"messages": messages, **tool_controls, **trace["generation_constraints"], **reasoning})
            tokens = await backend_post("/tokenize", {"content": template["prompt"], "parse_special": True})
            prompt_count = len(tokens["tokens"])
        else:
            # Conservative byte bound for local development; official serving uses tokenizer counts.
            prompt_count = len(json.dumps({"messages": messages, **tool_controls}).encode())
        if (
            prompt_count >= model.context_tokens
            or request["max_tokens"] is not None
            and prompt_count + request["max_tokens"] > model.context_tokens
        ):
            raise PromptLimitError("Prompt/context limit exceeded")
        body = {
            **routing,
            "messages": messages,
            "max_tokens": request["max_tokens"] if request["max_tokens"] is not None
            else model.context_tokens - prompt_count,
            "temperature": request["temperature"],
            "top_p": request["top_p"],
            "stream": False,
            **trace["generation_constraints"],
            **tool_controls,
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
        data = await backend_post("/v1/chat/completions", body)
        choice = data["choices"][0]
        usage = data["usage"]
        if not all(k in usage for k in ("prompt_tokens", "completion_tokens")):
            raise ValueError("Backend did not report authoritative usage")
        message = choice["message"]
        reasoning_content = message.get("reasoning_content", message.get("reasoning"))
        if reasoning_content is not None and not isinstance(reasoning_content, str):
            raise ValueError("Backend reasoning content must be text")
        assistant = {"role": "assistant", "content": message.get("content")}
        if assistant["content"] is not None and not isinstance(assistant["content"], str):
            raise ValueError("Backend content must be text or null")
        if message.get("tool_calls"):
            assistant["tool_calls"] = [ToolCall.model_validate(call).model_dump()
                                       for call in message["tool_calls"]]
        return GenerationResult(message.get("content") or "", usage, choice["finish_reason"], reasoning_content, assistant)

    async def cancel(self, request_id, reason="participant_cancelled"):
        with self.arena.store.transaction() as tx:
            trace = tx.get("inference", request_id)
            if trace["status"] not in ("queued", "running", "cancelled"):
                return
            pending = trace["status"] != "cancelled"
            if pending:
                trace.update(status="cancelled", reason=reason)
                tx.put("inference", request_id, trace)
        task = self.active.get(request_id)
        if task:
            if pending:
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
        if self.remote and pending:
            try:
                await self.remote.cancel(trace["game"], request_id)
            except Exception:
                if self.on_service_failure:
                    self.on_service_failure(trace["game"])
                raise
        self.wake.set()

    async def cancel_game(self, game_id, reason):
        # Restart recovery closes persisted work before a new gateway starts.
        # During this gateway's lifetime, outstanding owns all pending requests.
        ids = [rid for (gid, _), rid in self.outstanding.items() if gid == game_id]
        failures = []
        for request_id in ids:
            try:
                await self.cancel(request_id, reason)
            except Exception as exc:
                failures.append(exc)
        if failures:
            raise failures[0]

    async def cancel_closed_games(self, reason):
        pending_games = {gid for gid, _ in self.outstanding}
        if not pending_games:
            return
        with self.arena.store.transaction() as tx:
            closed = [
                gid for gid in pending_games
                if tx.get("game", gid)["status"] != "running"
            ]
        for game_id in closed:
            await self.cancel_game(game_id, reason)

    def read(self, token, request_id):
        with self.arena.store.transaction() as tx:
            entry, record = self.arena.agent_identity(token, tx)
            trace = tx.get("inference", request_id)
            if trace["entry"] != entry or trace["game"] != record["id"]:
                raise PermissionError("Inference output is private to its owner")
        return {k: v for k, v in trace.items() if k not in ("request", "model", "adapter", "team")}
