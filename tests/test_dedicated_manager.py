import asyncio
import hashlib
import json
import time
import zipfile

import httpx
import pytest
from pydantic import ValidationError

from chess_arena.adapters import AdapterManifest, pack_adapter, receive_adapter
from chess_arena.config import Model
from chess_arena.runpod_manager import (
    Allocation,
    BackendCall,
    CapacityError,
    Manager,
    ManagerConfig,
    WorkerLost,
    create_manager_app,
    model_identity,
)

TOKEN = "test-organizer-token-" + "a" * 32
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class FakeDriver:
    def __init__(self):
        self.started = []
        self.stopped = []
        self.live = set()
        self.paused = set()
        self.processing = set()
        self.entered = asyncio.Event()
        self.block = False
        self.fail_entry = None
        self.stuck = False
        self.calls = []
        self.delay = 0

    async def verify(self):
        pass

    async def telemetry(self):
        return {"gpu": ["0, simulated, 100, 1000, 50"]}

    async def launch(self, worker):
        self.started.append(worker)
        self.live.add(worker.handle)
        if worker.player.entry_id == self.fail_entry:
            raise WorkerLost("Startup failed")

    def alive(self, worker):
        if worker.handle not in self.live:
            raise WorkerLost("Lost worker")

    async def call(self, worker, path, body):
        self.alive(worker)
        self.processing.add(worker.handle)
        self.calls.append((worker, path, body))
        self.entered.set()
        try:
            if self.block:
                await asyncio.Event().wait()
            if self.delay:
                await asyncio.sleep(self.delay)
            if path == "/apply-template":
                return {"prompt": "prompt"}
            if path == "/tokenize":
                return {"tokens": [1, 2, 3]}
            output = "e2e4"
            for message in body.get("messages", []):
                try:
                    content = json.loads(message.get("content", ""))
                except (ValueError, TypeError):
                    continue
                if isinstance(content, dict) and content.get("legal_moves"):
                    output = content["legal_moves"][0]
            return {"choices": [{"message": {"content": output}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        finally:
            if not self.stuck:
                self.processing.discard(worker.handle)

    async def idle(self, worker):
        self.alive(worker)
        return worker.handle not in self.processing

    async def pause(self, worker):
        self.alive(worker)
        self.paused.add(worker.handle)

    async def resume(self, worker):
        self.alive(worker)
        self.paused.remove(worker.handle)

    async def stop(self, worker):
        self.stopped.append(worker.handle)
        self.live.discard(worker.handle)
        self.processing.discard(worker.handle)

    async def close(self):
        pass


def fixture(tmp_path):
    model = Model(checkpoint="/pod/base.gguf", revision="a" * 64, tokenizer_revision="a" * 64,
                  served_name="gemma", backend="llamacpp", quantization="Q4_K_M",
                  runtime_version="b" * 40)
    config = ManagerConfig(models={"gemma": model}, runtime_binary="/runtime/llama-server",
                           runtime_sha256="c" * 64, state_dir=str(tmp_path / "state"),
                           adapter_dir=str(tmp_path / "adapters"), adapter_max_bytes=4096,
                           gpus=[{"device": "0", "usable_mib": 1000}],
                           reservations={"gemma": {"base_mib": 200, "adapted_mib": 250}},
                           cancellation_seconds=0.1)
    driver = FakeDriver()
    return config, driver, Manager(config, driver)


def allocation(config, attempt="attempt-1", prefix="entry"):
    return Allocation(attempt_id=attempt, profile_digest=config.profile_digest,
                      players=[{"entry_id": f"{prefix}-{i}", "model_id": "gemma",
                                "identity": model_identity(config.models["gemma"])} for i in range(2)])


def bundle(tmp_path, config, content=b"GGUFadapter", source="d" * 64):
    gguf = tmp_path / f"{source[:4]}.gguf"
    gguf.write_bytes(content)
    manifest = AdapterManifest(model_id="gemma", base_sha256="a" * 64, runtime_version="b" * 40,
        source_digest=source, config_digest="e" * 64, base_config_digest="f" * 64,
        converter_sha256="0" * 64, gguf_sha256=hashlib.sha256(content).hexdigest(),
        bytes=len(content), rank=4, dtype="F16")
    path = tmp_path / f"{source[:4]}.zip"
    artifact_id = pack_adapter(gguf, manifest, path)
    receive_adapter(path, artifact_id, config.adapter_dir, config.models, config.adapter_max_bytes)
    return artifact_id, path, manifest


async def test_two_same_model_matches_get_four_distinct_workers_and_teardown(tmp_path):
    config, driver, manager = fixture(tmp_path)
    first = await manager.allocate(allocation(config))
    second = await manager.allocate(allocation(config, "attempt-2", "other"))
    assert len(set([*first["workers"].values(), *second["workers"].values()])) == 4
    assert len({w.port for w in driver.started}) == 4
    assert all(w.player.model_id == "gemma" and w.gpu == "0" for w in driver.started)
    assert "port" not in json.dumps(first) and "pid" not in json.dumps(first)
    with pytest.raises(CapacityError):
        await manager.allocate(allocation(config, "attempt-3", "third"))
    await manager.release("attempt-1")
    await manager.release("attempt-1")
    replay = await manager.allocate(allocation(config, "replay", "entry"))
    assert not set(replay["workers"].values()) & set(first["workers"].values())
    await manager.close()
    assert not driver.live and not manager.workers and not manager.pairs


async def test_base_and_two_adapters_have_separate_startup_bindings(tmp_path):
    config, driver, manager = fixture(tmp_path)
    one, _, manifest = bundle(tmp_path, config)
    two, _, second = bundle(tmp_path, config, b"GGUFdifferent", "1" * 64)
    request = allocation(config)
    request.players[0].adapter_artifact = one
    request.players[0].adapter_source = manifest.source_digest
    request.players[0].adapter_config = manifest.config_digest
    await manager.allocate(request)
    assert driver.started[0].adapter != driver.started[1].adapter
    assert driver.started[1].adapter is None
    await manager.release(request.attempt_id)
    request = allocation(config, "both-adapted")
    for player, artifact, identity in zip(request.players, [one, two], [manifest, second], strict=True):
        player.adapter_artifact, player.adapter_source, player.adapter_config = artifact, identity.source_digest, identity.config_digest
    await manager.allocate(request)
    assert driver.started[-1].adapter != driver.started[-2].adapter
    await manager.close()


async def test_atomic_failure_rolls_back_both_processes_and_reservations(tmp_path):
    config, driver, manager = fixture(tmp_path)
    driver.fail_entry = "entry-1"
    with pytest.raises(WorkerLost):
        await manager.allocate(allocation(config))
    assert len(driver.stopped) == 2 and not driver.live and not manager.workers
    driver.fail_entry = None
    await manager.allocate(allocation(config))
    await manager.close()


async def test_duplicate_allocation_is_idempotent_and_identity_cannot_change(tmp_path):
    config, driver, manager = fixture(tmp_path)
    request = allocation(config)
    pair = await manager.allocate(request)
    assert await manager.allocate(request) == pair and len(driver.started) == 2
    changed = allocation(config)
    changed.players[0].entry_id = "different"
    with pytest.raises(ValueError, match="different players"):
        await manager.allocate(changed)
    await manager.close()


async def test_cancellation_stops_generation_verifies_idle_and_blocks_late_operations(tmp_path):
    config, driver, manager = fixture(tmp_path)
    request = allocation(config)
    pair = await manager.allocate(request)
    handle = pair["workers"]["entry-0"]
    call = BackendCall(request_id="request-1", attempt_id=request.attempt_id, entry_id="entry-0",
                       path="/v1/chat/completions", body={"stream": False})
    driver.block = True
    task = asyncio.create_task(manager.call(handle, call))
    await driver.entered.wait()
    await manager.cancel(request.attempt_id, call.request_id)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not driver.processing
    with pytest.raises(WorkerLost, match="cancellation"):
        await manager.call(handle, call)
    await manager.suspend(request.attempt_id)
    assert len(driver.paused) == 2
    await manager.resume(request.attempt_id)
    assert not driver.paused
    await manager.close()


async def test_expiry_and_worker_loss_release_whole_pairs(tmp_path):
    config, driver, manager = fixture(tmp_path)
    await manager.start()
    await manager.allocate(allocation(config))
    manager.pairs["attempt-1"].deadline = time.monotonic() - 1
    with pytest.raises(WorkerLost, match="expired"):
        manager.renew("attempt-1")
    await asyncio.sleep(1.05)
    assert not manager.pairs and not driver.live
    pair = await manager.allocate(allocation(config, "attempt-2"))
    driver.live.remove(next(iter(pair["workers"].values())))
    await asyncio.sleep(1.05)
    assert not manager.pairs and not driver.live
    await manager.close()


async def test_stale_handles_wrong_entry_bad_model_and_profile_fail_closed(tmp_path):
    config, driver, manager = fixture(tmp_path)
    request = allocation(config)
    request.players[0].identity["revision"] = "1" * 64
    with pytest.raises(ValueError, match="identity"):
        await manager.allocate(request)
    request = allocation(config)
    request.profile_digest = "wrong"
    with pytest.raises(ValueError, match="profile"):
        await manager.allocate(request)
    pair = await manager.allocate(allocation(config))
    call = BackendCall(request_id="r", attempt_id="attempt-1", entry_id="entry-1",
                       path="/tokenize")
    with pytest.raises(WorkerLost):
        await manager.call(pair["workers"]["entry-0"], call)
    await manager.release("attempt-1")
    with pytest.raises(WorkerLost):
        await manager.call(pair["workers"]["entry-0"], call)
    assert not driver.calls
    await manager.close()


async def test_port_collision_is_skipped(tmp_path):
    import socket

    config, driver, manager = fixture(tmp_path)
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        config.port_start, config.port_end = port, min(port + 10, 65535)
        await manager.allocate(allocation(config))
        assert all(w.port != port for w in driver.started)
    await manager.close()


def test_adapter_cache_reuse_corruption_and_wrong_base(tmp_path):
    config, _, _ = fixture(tmp_path)
    artifact, path, manifest = bundle(tmp_path, config)
    assert receive_adapter(path, artifact, config.adapter_dir, config.models, 4096) == manifest
    changed = config.model_copy(deep=True)
    changed.models["gemma"].revision = "1" * 64
    with pytest.raises(ValueError, match="different base"):
        receive_adapter(path, artifact, config.adapter_dir, changed.models, 4096)
    with pytest.raises(ValueError, match="SHA-256"):
        receive_adapter(path, "0" * 64, config.adapter_dir, config.models, 4096)
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(zipfile.BadZipFile):
        receive_adapter(path, hashlib.sha256(path.read_bytes()).hexdigest(), config.adapter_dir, config.models, 4096)


@pytest.mark.parametrize("name", ["../adapter.gguf", "/adapter.gguf", "extra.txt"])
def test_bundle_never_extracts_arbitrary_paths(tmp_path, name):
    config, _, _ = fixture(tmp_path)
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr(name, b"GGUF")
    with pytest.raises(ValueError, match="exactly"):
        receive_adapter(path, hashlib.sha256(path.read_bytes()).hexdigest(), config.adapter_dir, config.models, 4096)


def test_insufficient_memory_profile_rejected_and_digest_changes_with_capacity(tmp_path):
    config, _, _ = fixture(tmp_path)
    value = config.model_dump()
    value["gpus"][0]["usable_mib"] = 999
    with pytest.raises(ValidationError, match="largest adapted"):
        ManagerConfig.model_validate(value)
    before = config.profile_digest
    config.reservations["gemma"].base_mib += 1
    assert config.profile_digest != before


async def test_manager_http_auth_upload_and_failed_cancellation_destroys_pair(tmp_path):
    config, driver, _ = fixture(tmp_path)
    app = create_manager_app(config, TOKEN, driver)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://manager") as client:
        assert (await client.get("/v1/status")).status_code == 401
        assert (await client.get("/v1/status", headers=AUTH)).json()["active_workers"] == 0
        assert (await client.get("/v1/telemetry", headers=AUTH)).json()["gpu"]
        artifact, path, _ = bundle(tmp_path, config)
        response = await client.put(f"/v1/adapters/{artifact}", headers=AUTH, content=path.read_bytes())
        assert response.status_code == 200
        pair = (await client.post("/v1/attempts", headers=AUTH, json=allocation(config).model_dump())).json()
        driver.block = driver.stuck = True
        task = asyncio.create_task(client.post(f"/v1/workers/{pair['workers']['entry-0']}/call", headers=AUTH, json={
            "request_id": "request", "attempt_id": "attempt-1", "entry_id": "entry-0",
            "path": "/v1/chat/completions", "body": {"stream": False}}))
        await driver.entered.wait()
        response = await client.delete("/v1/attempts/attempt-1/requests/request", headers=AUTH)
        assert response.status_code == 410 and not driver.live
        assert (await task).status_code == 409
    await app.state.manager.close()


async def test_native_command_has_one_slot_full_offload_fixed_adapter_and_private_auth(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from chess_arena.runpod_manager import NativeDriver, Player, Worker

    config, _, _ = fixture(tmp_path)
    native = NativeDriver(config)
    native.owner = "private-owner"
    adapter = tmp_path / "adapter.gguf"
    worker = Worker("private-handle", Player.model_validate(allocation(config).players[0].model_dump()),
                    "0", 250, 19000, adapter)
    calls = []

    async def spawn(*command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=None)

    async def response(request):
        assert request.headers["Authorization"] == "Bearer private-handle"
        data = {
            "/health": {"status": "ok"},
            "/props": {"model_path": "/pod/base.gguf", "model_alias": "gemma", "total_slots": 1,
                       "build_info": "b" * 40},
            "/lora-adapters": [{"id": 0, "path": str(adapter), "scale": 1}],
        }[request.url.path]
        return httpx.Response(200, json=data)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setenv("CHESS_RUNPOD_TOKEN", "manager-secret")
    monkeypatch.setenv("LLAMA_ARG_LORA", "another-teams-adapter")
    await native.client.aclose()
    native.client = httpx.AsyncClient(transport=httpx.MockTransport(response))
    try:
        await native.launch(worker)
        command, kwargs = calls[0]
        assert command[command.index("-np") + 1] == "1"
        assert command[command.index("-ngl") + 1] == "all"
        assert command[command.index("--fit") + 1] == "off"
        assert command[-2:] == ("--lora", str(adapter))
        assert "--lora-init-without-apply" not in command
        assert kwargs["start_new_session"] and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
        assert "CHESS_RUNPOD_TOKEN" not in kwargs["env"] and "LLAMA_ARG_LORA" not in kwargs["env"]
    finally:
        worker.log.close()
        await native.close()
