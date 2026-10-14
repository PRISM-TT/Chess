"""Organizer-only, leased pairs of native llama.cpp workers on a Linux GPU Pod."""

import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import tempfile
import time
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import Field, model_validator

from .adapters import AdapterManifest, receive_adapter
from .config import Model, Strict
from .intake import hash_file


def model_identity(model):
    return model.model_dump(include={"revision", "tokenizer_revision", "runtime_version",
                                     "quantization", "weight_bits", "context_tokens", "served_name",
                                     "compute_dtype", "cache_dtype"})


class GPU(Strict):
    device: str
    usable_mib: int = Field(gt=0)


class Reservation(Strict):
    base_mib: int = Field(gt=0)
    adapted_mib: int = Field(gt=0)

    @model_validator(mode="after")
    def adapted_includes_base(self):
        if self.adapted_mib < self.base_mib:
            raise ValueError("Adapted reservation must include base weights and context")
        return self


class ManagerConfig(Strict):
    models: dict[str, Model]
    runtime_binary: str
    runtime_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    state_dir: str = "/workspace/chess/manager"
    adapter_dir: str = "/workspace/chess/adapters"
    adapter_max_bytes: int = Field(default=512 * 1024 * 1024, gt=0)
    max_concurrent_matches: int = Field(default=2, ge=2)
    gpus: list[GPU] = Field(min_length=1)
    reservations: dict[str, Reservation]
    rehearsed: bool = False
    startup_seconds: float = Field(default=600, gt=0)
    cancellation_seconds: float = Field(default=5, gt=0)
    lease_seconds: float = Field(default=30, gt=2)
    port_start: int = Field(default=19000, ge=1024, le=65535)
    port_end: int = Field(default=19999, ge=1024, le=65535)

    @model_validator(mode="after")
    def validate_profile(self):
        if self.port_end < self.port_start or self.port_end - self.port_start + 1 < 2 * self.max_concurrent_matches:
            raise ValueError("Worker port range is too small")
        if len({g.device for g in self.gpus}) != len(self.gpus):
            raise ValueError("GPU devices must be distinct")
        if set(self.models) != set(self.reservations):
            raise ValueError("Every approved model needs a measured memory reservation")
        if any(m.backend != "llamacpp" or m.weight_bits != 4 or m.quantization != "Q4_K_M"
               or m.llama_adapters for m in self.models.values()):
            raise ValueError("Dedicated workers require Q4_K_M bases without shared adapter registries")
        largest = max(r.adapted_mib for r in self.reservations.values())
        if sum(g.usable_mib // largest for g in self.gpus) < 2 * self.max_concurrent_matches:
            raise ValueError("Profile cannot fit the configured number of largest adapted workers")
        return self

    @property
    def profile_digest(self):
        value = self.model_dump(include={"gpus", "reservations", "max_concurrent_matches", "rehearsed"})
        value["models"] = {k: model_identity(v) for k, v in self.models.items()}
        value["runtime_sha256"] = self.runtime_sha256
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Player(Strict):
    entry_id: str = Field(min_length=1, max_length=256)
    model_id: str
    identity: dict
    adapter_artifact: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    adapter_source: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    adapter_config: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Allocation(Strict):
    attempt_id: str = Field(min_length=1, max_length=256)
    players: list[Player] = Field(min_length=2, max_length=2)
    profile_digest: str | None = None

    @model_validator(mode="after")
    def distinct_players(self):
        if self.players[0].entry_id == self.players[1].entry_id:
            raise ValueError("A worker pair needs two distinct entries")
        return self


class BackendCall(Strict):
    request_id: str = Field(min_length=1, max_length=256)
    attempt_id: str
    entry_id: str
    path: str
    body: dict = Field(default_factory=dict)


@dataclass
class Worker:
    handle: str
    player: Player
    gpu: str
    reservation: int
    port: int
    adapter: Path | None
    process: object = None
    log: object = None
    tasks: dict = field(default_factory=dict)
    paused: bool = False


@dataclass
class Pair:
    request: Allocation
    workers: list[Worker]
    deadline: float
    state: str = "preparing"
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    error: Exception | None = None
    control_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    requests: dict = field(default_factory=dict)
    cancelled: set = field(default_factory=set)
    created: float = field(default_factory=time.monotonic)
    loading_seconds: float | None = None


class CapacityError(Exception):
    pass


class WorkerLost(Exception):
    pass


class NativeDriver:
    def __init__(self, config):
        self.config = config
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=2), trust_env=False,
                                       limits=httpx.Limits(max_keepalive_connections=0))
        self.logs = Path(config.state_dir) / "logs"
        self.logs.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock_file = None
        self.owner = None

    async def verify(self):
        if not Path("/proc/self/stat").exists():
            raise RuntimeError("The RunPod manager requires Linux")
        self.lock_file = (Path(self.config.state_dir) / "manager.lock").open("w")
        fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner_file = Path(self.config.state_dir) / "owner"
        if not owner_file.exists():
            owner_file.write_text(secrets.token_hex(32))
            owner_file.chmod(0o600)
        self.owner = owner_file.read_text().strip()
        binary = Path(self.config.runtime_binary).resolve()
        # Kill only orphan process groups carrying our private owner marker and exact binary.
        for folder in Path("/proc").iterdir():
            if not folder.name.isdigit():
                continue
            try:
                environment = (folder / "environ").read_bytes().split(b"\0")
                command = (folder / "cmdline").read_bytes().split(b"\0")[0]
                pid = int(folder.name)
                if (f"CHESS_MANAGER_OWNER={self.owner}".encode() in environment
                        and command == str(binary).encode() and os.getpgid(pid) == pid):
                    os.killpg(pid, signal.SIGCONT)
                    os.killpg(pid, signal.SIGKILL)
            except (OSError, ValueError):
                continue
        if hash_file(binary) != self.config.runtime_sha256:
            raise ValueError("Runtime executable differs from frozen SHA-256")
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total",
                                           "--format=csv,noheader,nounits"], text=True)
        available = {row.split(",")[0].strip(): int(row.split(",")[1]) for row in devices.splitlines()}
        for gpu in self.config.gpus:
            if gpu.device not in available or gpu.usable_mib > int(available[gpu.device] * 0.9):
                raise ValueError("GPU profile differs from hardware or leaves less than 10% headroom")
        for model in self.config.models.values():
            if hash_file(model.checkpoint) != model.revision:
                raise ValueError("Base GGUF differs from pinned SHA-256")

    async def launch(self, worker):
        model = self.config.models[worker.player.model_id]
        command = [str(Path(self.config.runtime_binary).resolve()), "-m", model.checkpoint,
                   "-ngl", "all", "--fit", "off", "--offline", "-c", str(model.context_tokens), "-np", "1",
                   "-ctk", "f16" if model.cache_dtype == "unverified" else model.cache_dtype,
                   "-ctv", "f16" if model.cache_dtype == "unverified" else model.cache_dtype,
                   "-t", "2", "-tb", "2", "--host", "127.0.0.1", "--port", str(worker.port),
                   "--alias", model.served_name, "--jinja", "--reasoning", "auto", "--no-webui",
                   "--api-key", worker.handle,
                   "--cache-ram", "0", "--no-cache-idle-slots", "--slots", "--metrics"]
        if worker.adapter:
            command += ["--lora", str(worker.adapter)]
        worker.log = (self.logs / f"{worker.handle}.log").open("wb")
        environment = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")
                       and k not in {"CHESS_RUNPOD_TOKEN", "CHESS_OPERATOR_TOKEN", "CHESS_DATABASE_URL", "HF_TOKEN"}}
        worker.process = await asyncio.create_subprocess_exec(
            *command, env=environment | {"CUDA_VISIBLE_DEVICES": worker.gpu,
                                       "CHESS_MANAGER_OWNER": self.owner},
            start_new_session=True, stdout=worker.log, stderr=asyncio.subprocess.STDOUT,
        )
        async with asyncio.timeout(self.config.startup_seconds):
            while True:
                self.alive(worker)
                try:
                    response = await self.client.get(self.url(worker) + "/health", headers=self.headers(worker), timeout=2)
                    if response.status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.2)
            props = await self.client.get(self.url(worker) + "/props", headers=self.headers(worker), timeout=2)
            props.raise_for_status()
            data = props.json()
            if (Path(data["model_path"]).resolve() != Path(model.checkpoint).resolve()
                    or data["model_alias"] != model.served_name or data["total_slots"] != 1
                    or (model.runtime_version or "").split("+")[0][:7] not in str(data.get("build_info", ""))):
                raise WorkerLost("Worker identity does not match pinned model/runtime")
            adapters = await self.client.get(self.url(worker) + "/lora-adapters", headers=self.headers(worker), timeout=2)
            adapters.raise_for_status()
            loaded = adapters.json()
            if worker.adapter:
                if (len(loaded) != 1 or loaded[0].get("id") != 0
                        or Path(loaded[0]["path"]).resolve() != worker.adapter.resolve()
                        or loaded[0].get("scale") != 1):
                    raise WorkerLost("The requested adapter was not applied")
            elif loaded:
                raise WorkerLost("Base-only worker unexpectedly has adapters")

    @staticmethod
    def url(worker):
        return f"http://127.0.0.1:{worker.port}"

    @staticmethod
    def headers(worker):
        return {"Authorization": f"Bearer {worker.handle}"}

    @staticmethod
    def alive(worker):
        if worker.process is None or worker.process.returncode is not None:
            raise WorkerLost("Dedicated worker exited")

    async def call(self, worker, path, body):
        self.alive(worker)
        response = await self.client.post(self.url(worker) + path, json=body, headers=self.headers(worker))
        response.raise_for_status()
        return response.json()

    async def idle(self, worker):
        self.alive(worker)
        response = await self.client.get(self.url(worker) + "/slots", headers=self.headers(worker), timeout=2)
        response.raise_for_status()
        slots = response.json()
        return len(slots) == 1 and all(item.get("is_processing") is False for item in slots)

    async def pause(self, worker):
        self.alive(worker)
        os.killpg(worker.process.pid, signal.SIGSTOP)
        state = Path(f"/proc/{worker.process.pid}/status").read_text()
        if not any(line.startswith("State:") and "T" in line for line in state.splitlines()):
            # The signal is asynchronous; allow the scheduler to establish the barrier.
            await asyncio.sleep(0.05)
            state = Path(f"/proc/{worker.process.pid}/status").read_text()
            if not any(line.startswith("State:") and "T" in line for line in state.splitlines()):
                raise WorkerLost("Worker suspension barrier failed")

    async def resume(self, worker):
        self.alive(worker)
        os.killpg(worker.process.pid, signal.SIGCONT)

    async def stop(self, worker):
        if worker.process and worker.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(worker.process.pid, signal.SIGCONT)
                os.killpg(worker.process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(worker.process.wait(), timeout=3)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(worker.process.pid, signal.SIGKILL)
                await worker.process.wait()
        if worker.log:
            worker.log.close()

    async def close(self):
        await self.client.aclose()
        if self.lock_file:
            self.lock_file.close()

    async def telemetry(self):
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        output, _ = await asyncio.wait_for(process.communicate(), timeout=5)
        if process.returncode:
            raise WorkerLost("GPU telemetry failed")
        return {"gpu": output.decode().strip().splitlines()}


class Manager:
    def __init__(self, config, driver=None):
        self.config = config
        Path(config.state_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
        self.driver = driver or NativeDriver(config)
        self.pairs = {}
        self.workers = {}
        self.lock = asyncio.Lock()
        self.reaper = None
        self.closed = False

    async def start(self):
        await self.driver.verify()
        self.reaper = asyncio.create_task(self.reap())

    def response(self, pair):
        return {"attempt_id": pair.request.attempt_id, "state": pair.state,
                "profile_digest": self.config.profile_digest, "rehearsed": self.config.rehearsed,
                "lease_seconds": self.config.lease_seconds,
                "loading_seconds": pair.loading_seconds,
                "workers": {w.player.entry_id: w.handle for w in pair.workers}}

    def adapter(self, player):
        if not player.adapter_artifact:
            if player.adapter_source or player.adapter_config:
                raise ValueError("Adapter provenance supplied without an artifact")
            return None
        root = Path(self.config.adapter_dir) / player.adapter_artifact
        manifest = AdapterManifest.model_validate_json((root / "manifest.json").read_text())
        model = self.config.models[player.model_id]
        if (manifest.model_id != player.model_id or manifest.base_sha256 != model.revision
                or manifest.runtime_version != model.runtime_version
                or manifest.source_digest != player.adapter_source
                or manifest.config_digest != player.adapter_config):
            raise ValueError("Frozen entry adapter identity mismatch")
        gguf = root / "adapter.gguf"
        if hash_file(gguf) != manifest.gguf_sha256 or gguf.stat().st_size != manifest.bytes:
            raise ValueError("Cached GGUF adapter changed")
        return gguf

    async def allocate(self, request):
        if request.profile_digest and request.profile_digest != self.config.profile_digest:
            raise ValueError("GPU profile differs from the local frozen configuration")
        async with self.lock:
            if self.closed:
                raise WorkerLost("Manager is shutting down")
            existing = self.pairs.get(request.attempt_id)
            if existing:
                if existing.request != request:
                    raise ValueError("Attempt ID already binds different players")
                pair = existing
                owner = False
            else:
                if len(self.pairs) >= self.config.max_concurrent_matches:
                    raise CapacityError("Concurrent match capacity exhausted")
                remaining = {g.device: g.usable_mib for g in self.config.gpus}
                for worker in self.workers.values():
                    remaining[worker.gpu] -= worker.reservation
                selected = []
                ports = {w.port for w in self.workers.values()}
                for player in request.players:
                    model = self.config.models.get(player.model_id)
                    if not model or model_identity(model) != player.identity:
                        raise ValueError("Player model identity differs from approved registry")
                    adapter = await asyncio.to_thread(self.adapter, player)
                    reservation = self.config.reservations[player.model_id]
                    needed = reservation.adapted_mib if adapter else reservation.base_mib
                    devices = [device for device, amount in remaining.items() if amount >= needed]
                    if not devices:
                        raise CapacityError("GPU memory reservation exhausted")
                    device = min(devices, key=lambda d: (remaining[d], d))
                    remaining[device] -= needed
                    port = self.free_port(ports)
                    ports.add(port)
                    selected.append(Worker(secrets.token_hex(24), player, device, needed, port, adapter))
                pair = Pair(request, selected, time.monotonic() + self.config.startup_seconds + self.config.lease_seconds)
                self.pairs[request.attempt_id] = pair
                for worker in selected:
                    self.workers[worker.handle] = worker
                owner = True
        if not owner:
            await pair.ready.wait()
            if pair.error:
                raise WorkerLost("Previous pair startup failed") from pair.error
            if pair.state != "running":
                raise WorkerLost("Pair was closed during startup")
            return self.response(pair)
        try:
            # control_lock makes release/shutdown wait until launch is either complete or cancelled.
            async with pair.control_lock:
                tasks = [asyncio.create_task(self.driver.launch(w)) for w in pair.workers]
                try:
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
                    for task in done:
                        task.result()
                    await asyncio.gather(*pending)
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                pair.state = "running"
                pair.loading_seconds = time.monotonic() - pair.created
                pair.deadline = time.monotonic() + self.config.lease_seconds
            return self.response(pair)
        except BaseException as exc:
            pair.error = exc
            await self.release(request.attempt_id)
            raise
        finally:
            pair.ready.set()

    def free_port(self, occupied):
        for port in range(self.config.port_start, self.config.port_end + 1):
            if port in occupied:
                continue
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError:
                    continue
            return port
        raise CapacityError("No free worker port")

    def pair(self, attempt_id):
        pair = self.pairs.get(attempt_id)
        if not pair or pair.state == "closing" or pair.deadline <= time.monotonic():
            raise WorkerLost("Attempt lease is absent or expired")
        return pair

    def renew(self, attempt_id):
        pair = self.pair(attempt_id)
        for worker in pair.workers:
            self.driver.alive(worker)
        pair.deadline = time.monotonic() + self.config.lease_seconds
        return self.response(pair)

    async def call(self, handle, request):
        pair = self.pair(request.attempt_id)
        worker = self.workers.get(handle)
        if (not worker or worker not in pair.workers or worker.player.entry_id != request.entry_id):
            raise WorkerLost("Stale or mismatched worker handle")
        if pair.state != "running":
            raise WorkerLost("Attempt is not admitting inference")
        if request.request_id in pair.cancelled:
            raise WorkerLost("Request has crossed a cancellation barrier")
        if request.request_id in pair.requests and pair.requests[request.request_id] != handle:
            raise ValueError("Request ID is already bound to another player")
        if request.path not in ("/apply-template", "/tokenize", "/v1/chat/completions"):
            raise ValueError("Unsupported worker operation")
        if request.request_id in worker.tasks or worker.tasks:
            raise CapacityError("Player already has an active backend operation")
        body = dict(request.body)
        if "lora" in body:
            raise ValueError("Adapters are bound at startup, not selected by requests")
        if request.path == "/v1/chat/completions":
            if body.get("stream") is not False:
                raise ValueError("Only non-streaming organizer calls are supported")
            body["model"] = self.config.models[worker.player.model_id].served_name
        task = asyncio.create_task(self.driver.call(worker, request.path, body))
        pair.requests[request.request_id] = handle
        worker.tasks[request.request_id] = task
        try:
            return await task
        finally:
            if worker.tasks.get(request.request_id) is task:
                worker.tasks.pop(request.request_id, None)

    async def idle_barrier(self, worker):
        async with asyncio.timeout(self.config.cancellation_seconds):
            while not await self.driver.idle(worker):
                await asyncio.sleep(0.05)

    async def cancel(self, attempt_id, request_id=None):
        pair = self.pair(attempt_id)
        if pair.state == "suspended":
            return
        if request_id is not None:
            pair.cancelled.add(request_id)
        for worker in pair.workers:
            if request_id is not None and pair.requests.get(request_id) != worker.handle:
                continue
            tasks = [task for rid, task in worker.tasks.items() if request_id is None or rid == request_id]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.idle_barrier(worker)

    async def suspend(self, attempt_id):
        pair = self.pair(attempt_id)
        async with pair.control_lock:
            if pair.state == "suspended":
                return self.response(pair)
            if pair.state != "running":
                raise WorkerLost("Pair is not ready for suspension")
            pair.state = "suspending"
            try:
                await self.cancel(attempt_id)
                for worker in pair.workers:
                    await self.idle_barrier(worker)
                    await self.driver.pause(worker)
                    worker.paused = True
                pair.state = "suspended"
            except BaseException:
                # A partial barrier must never leave usable opponent workers.
                pair.state = "broken"
                raise
        return self.response(pair)

    async def resume(self, attempt_id):
        pair = self.pair(attempt_id)
        async with pair.control_lock:
            if pair.state != "suspended":
                raise WorkerLost("Pair has no verified suspension barrier")
            for worker in pair.workers:
                await self.driver.resume(worker)
                worker.paused = False
                await self.idle_barrier(worker)
            pair.state = "running"
        return self.response(pair)

    async def release(self, attempt_id):
        pair = self.pairs.get(attempt_id)
        if not pair:
            return
        async with pair.control_lock:
            pair.state = "closing"
            for worker in pair.workers:
                for task in list(worker.tasks.values()):
                    task.cancel()
                await asyncio.gather(*list(worker.tasks.values()), return_exceptions=True)
                await self.driver.stop(worker)
            async with self.lock:
                if self.pairs.get(attempt_id) is pair:
                    self.pairs.pop(attempt_id, None)
                for worker in pair.workers:
                    self.workers.pop(worker.handle, None)

    async def reap(self):
        while True:
            await asyncio.sleep(min(1, self.config.lease_seconds / 3))
            for attempt_id, pair in list(self.pairs.items()):
                lost = False
                if pair.state != "preparing":
                    try:
                        for worker in pair.workers:
                            self.driver.alive(worker)
                    except WorkerLost:
                        lost = True
                if pair.deadline <= time.monotonic() or lost or pair.state == "broken":
                    await self.release(attempt_id)

    async def close(self):
        self.closed = True
        if self.reaper:
            self.reaper.cancel()
            await asyncio.gather(self.reaper, return_exceptions=True)
        for attempt_id in list(self.pairs):
            await self.release(attempt_id)
        await self.driver.close()


def create_manager_app(config, token, driver=None):
    if not token or len(token) < 32:
        raise ValueError("Set an organizer manager token of at least 32 characters")
    manager = Manager(config, driver)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await manager.start()
            yield
        finally:
            await manager.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.manager = manager

    async def authenticate(authorization: str | None = Header(default=None)):
        if not secrets.compare_digest(authorization or "", f"Bearer {token}"):
            raise HTTPException(401, "Organizer authentication required")

    @app.exception_handler(CapacityError)
    async def capacity_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(WorkerLost)
    async def lost_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=410)

    @app.exception_handler(ValueError)
    async def input_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(zipfile.BadZipFile)
    async def archive_error(request, exc):
        return JSONResponse({"detail": "Incomplete or corrupt adapter ZIP"}, status_code=400)

    @app.exception_handler(httpx.HTTPError)
    async def backend_error(request, exc):
        return JSONResponse({"detail": "Dedicated model backend failed"}, status_code=502)

    auth = [Depends(authenticate)]

    @app.get("/v1/status", dependencies=auth)
    async def status():
        return {"profile_digest": config.profile_digest, "rehearsed": config.rehearsed,
                "max_concurrent_matches": config.max_concurrent_matches,
                "active_matches": len(manager.pairs), "active_workers": len(manager.workers),
                "lease_seconds": config.lease_seconds,
                "models": {k: model_identity(m) for k, m in config.models.items()}}

    @app.get("/v1/telemetry", dependencies=auth)
    async def telemetry():
        resources = await manager.driver.telemetry()
        return {"utc_seconds": time.time(), **resources, "workers": [
            {"handle": w.handle, "model_id": w.player.model_id, "entry_id": w.player.entry_id,
             "gpu": w.gpu, "reserved_mib": w.reservation, "paused": w.paused,
             "active_requests": len(w.tasks)} for w in manager.workers.values()]}

    @app.put("/v1/adapters/{artifact_id}", dependencies=auth)
    async def upload(artifact_id: str, request: Request):
        if len(artifact_id) != 64 or any(c not in "0123456789abcdef" for c in artifact_id):
            raise ValueError("Invalid artifact SHA-256")
        with tempfile.TemporaryDirectory(dir=config.state_dir, prefix="incoming-") as temporary:
            bundle = Path(temporary) / "bundle.zip"
            total = 0
            with bundle.open("wb") as output:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > config.adapter_max_bytes + 65536:
                        raise HTTPException(413, "Adapter bundle exceeds limit")
                    output.write(chunk)
            try:
                manifest = await asyncio.to_thread(receive_adapter, bundle, artifact_id,
                                                   config.adapter_dir, config.models, config.adapter_max_bytes)
            except (OSError, KeyError) as exc:
                raise ValueError("Incomplete adapter bundle") from exc
        return {"artifact_id": artifact_id, "manifest": manifest.model_dump()}

    @app.get("/v1/adapters/{artifact_id}", dependencies=auth)
    async def cached_adapter(artifact_id: str):
        if len(artifact_id) != 64 or any(c not in "0123456789abcdef" for c in artifact_id):
            raise ValueError("Invalid artifact SHA-256")
        root = Path(config.adapter_dir) / artifact_id
        if not root.exists():
            raise HTTPException(404, "Adapter is not cached")
        manifest = AdapterManifest.model_validate_json((root / "manifest.json").read_text())
        if await asyncio.to_thread(hash_file, root / "adapter.gguf") != manifest.gguf_sha256:
            raise ValueError("Cached adapter is corrupt")
        return {"artifact_id": artifact_id, "manifest": manifest.model_dump()}

    @app.post("/v1/attempts", dependencies=auth)
    async def allocate(request: Allocation):
        return await manager.allocate(request)

    @app.post("/v1/attempts/{attempt_id}/renew", dependencies=auth)
    async def renew(attempt_id: str):
        return manager.renew(attempt_id)

    @app.post("/v1/attempts/{attempt_id}/suspend", dependencies=auth)
    async def suspend(attempt_id: str):
        return await manager.suspend(attempt_id)

    @app.post("/v1/attempts/{attempt_id}/resume", dependencies=auth)
    async def resume(attempt_id: str):
        return await manager.resume(attempt_id)

    @app.delete("/v1/attempts/{attempt_id}", dependencies=auth)
    async def release(attempt_id: str):
        await manager.release(attempt_id)
        return {"released": True}

    @app.delete("/v1/attempts/{attempt_id}/requests/{request_id}", dependencies=auth)
    async def cancel(attempt_id: str, request_id: str):
        try:
            await manager.cancel(attempt_id, request_id)
        except (TimeoutError, WorkerLost, httpx.HTTPError):
            await manager.release(attempt_id)
            raise WorkerLost("Remote cancellation could not establish an idle slot") from None
        return {"cancelled": True}

    @app.post("/v1/workers/{handle}/call", dependencies=auth)
    async def call(handle: str, request: BackendCall):
        try:
            return await manager.call(handle, request)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise
            # Explicit cancellation can arrive through another control connection.
            return JSONResponse({"detail": "Request cancelled"}, status_code=409)

    return app
