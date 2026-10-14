"""Long-lived JSONL harnesses and paired execution barriers.

Official containers have no network at all. A read-only mounted Unix HTTP socket
exposes only the scoped inference API. No Docker socket, host credentials, GPU,
practice endpoint or another entry's directory is mounted.
"""

import asyncio
import contextlib
import json
import logging
import math
import os
import signal
import socket
import sys
import tempfile
from pathlib import Path

import httpx
import uvicorn

from . import game
from .inference import inference_capabilities
from .remote import RemoteLost
from .store import uid


def _reject_json_constant(value):
    raise ValueError(f"Non-standard JSON number: {value}")


def _parse_finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number is outside the finite range")
    return number


def docker_command(image, name, socket_dir, token, settings):
    if not image.startswith("sha256:"):
        raise ValueError("Run an immutable Docker image ID")
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--user=65532:65532",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        f"--cpus={settings.cpu_limit}",
        f"--memory={settings.memory_mb}m",
        f"--memory-swap={settings.memory_mb}m",
        f"--pids-limit={settings.pids_limit}",
        "--ipc=none",
        f"--tmpfs=/tmp:rw,noexec,nosuid,nodev,size={settings.workspace_mb}m,mode=1777",
        "--mount",
        (f"type=volume,src={socket_dir.removeprefix('volume:')},dst=/run/inference,readonly"
         if socket_dir.startswith("volume:") else f"type=bind,src={socket_dir},dst=/run/inference,readonly"),
        "--log-driver=none",
        "-e",
        "CHESS_INFERENCE_SOCKET=/run/inference/gateway.sock",
        "-e",
        f"CHESS_INFERENCE_TOKEN={token}",
        image,
    ]


class Session:
    def __init__(self, arena, entry, token, socket_dir, socket_volume=None):
        self.arena, self.entry, self.token, self.socket_dir = arena, entry, token, socket_dir
        self.name = uid("harness")
        self.process = None
        self.logs = bytearray()
        self.log_task = None
        self.paused = False
        self.socket_volume = socket_volume

    async def start(self):
        settings = self.arena.settings
        docker = self.entry["harness"] == "docker"
        cwd = None
        if settings.mode == "official" and not docker:
            raise ValueError("Official execution requires Docker isolation")
        if docker:
            command = docker_command(
                self.entry["image_digest"], self.name,
                f"volume:{self.socket_volume}" if self.socket_volume else self.socket_dir, self.token, settings
            )
            env = os.environ.copy()
        else:
            command = [sys.executable, "-m", "chess_arena.rehearsal"]
            env = os.environ | {
                "CHESS_INFERENCE_SOCKET": str(Path(self.socket_dir) / "gateway.sock"),
                "CHESS_INFERENCE_TOKEN": self.token,
                "PYTHONUNBUFFERED": "1",
            }
            if self.entry["harness"] == "local":
                cwd = Path(self.entry["local_path"]).resolve()
                command = [sys.executable, "-m", "chess_sdk", "run"]
                env["PYTHONPATH"] = str(cwd / "src")
        self.process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=cwd,
            start_new_session=True,
            limit=settings.message_bytes + 1,
        )
        self.log_task = asyncio.create_task(self.drain_logs())

    async def drain_logs(self):
        total = 0
        while data := await self.process.stderr.read(4096):
            total += len(data)
            if total > self.arena.settings.log_bytes:
                # A total log budget prevents unbounded disk and stderr CPU abuse.
                await self.kill()
                return
            self.logs.extend(data)
            logging.getLogger(__name__).error("Harness stderr entry=%s process=%s: %s", self.entry["id"], self.name, data.decode("utf-8", errors="replace"))

    async def send(self, payload):
        data = json.dumps(payload, separators=(",", ":")).encode() + b"\n"
        if len(data) > self.arena.settings.message_bytes:
            raise RuntimeError("Organizer observation exceeds protocol line budget")
        self.process.stdin.write(data)
        await asyncio.wait_for(self.process.stdin.drain(), timeout=2)

    async def read(self):
        try:
            line = await self.process.stdout.readline()
        except ValueError as exc:
            raise RuntimeError("Harness exceeded protocol line budget") from exc
        timestamp = self.arena.now()
        if not line:
            raise EOFError("Harness exited")
        if len(line) > self.arena.settings.message_bytes or not line.endswith(b"\n"):
            raise RuntimeError("Incomplete or oversized protocol line")
        try:
            payload = json.loads(
                line,
                parse_constant=_reject_json_constant,
                parse_float=_parse_finite_float,
            )
        except (ValueError, UnicodeError):
            return {"type": "malformed"}, timestamp
        return payload if isinstance(payload, dict) else {"type": "malformed"}, timestamp

    async def pause(self):
        if self.entry["harness"] == "docker":
            await self.docker_control("pause")
        else:
            os.killpg(self.process.pid, signal.SIGSTOP)
        self.paused = True

    async def resume(self):
        if self.entry["harness"] == "docker":
            await self.docker_control("unpause")
        else:
            os.killpg(self.process.pid, signal.SIGCONT)
        self.paused = False

    async def docker_control(self, operation):
        proc = await asyncio.create_subprocess_exec(
            "docker",
            operation,
            self.name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        code = await asyncio.wait_for(proc.wait(), timeout=5)
        if code:
            raise RuntimeError(f"Docker {operation} failed")

    async def kill(self):
        if not self.process:
            return
        if self.entry["harness"] == "docker":
            with contextlib.suppress(Exception):
                await self.docker_control("kill")
        if self.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGCONT)
                os.killpg(self.process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(self.process.wait(), self.arena.settings.shutdown_seconds)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                await self.process.wait()

    async def close(self):
        if self.process and self.process.returncode is None and not self.paused:
            with contextlib.suppress(Exception):
                await self.send({"type": "shutdown"})
                await asyncio.wait_for(self.process.wait(), self.arena.settings.shutdown_seconds)
        await self.kill()
        if self.log_task and self.log_task is not asyncio.current_task():
            await asyncio.gather(self.log_task, return_exceptions=True)


class ActiveGame:
    def __init__(self, arena, gateway, claim, sessions):
        self.arena, self.gateway, self.claim, self.sessions = arena, gateway, claim, sessions
        self.game_id = claim["game"]["id"]
        self.lock = asyncio.Lock()
        self.reader_tasks = []
        self.inbox = asyncio.Queue(maxsize=32)
        self.pending_receipts = {}
        self.lease_task = None

    async def renew_lease(self):
        while True:
            try:
                self.arena.heartbeat(self.game_id, self.claim["game"]["worker"])
            except ValueError:
                return
            if self.gateway.remote:
                try:
                    await self.gateway.remote.renew(self.game_id)
                except RemoteLost:
                    self.arena.invalidate(self.game_id, "remote_worker_lost")
                    return
                except httpx.HTTPError as exc:
                    logging.getLogger(__name__).warning(
                        "RunPod lease renewal failed game=%s error=%s status=%s",
                        self.game_id, type(exc).__name__,
                        exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None,
                    )
                    if self.arena.get_game(self.game_id)["status"] == "running":
                        # Local clocks/harnesses stop immediately. Remote workers stop at lease expiry
                        # if the tunnel cannot carry the cancellation/suspension barrier.
                        with contextlib.suppress(Exception):
                            await self.pause("runpod_connection_failure")
            lease = min(self.arena.settings.lease_seconds,
                        self.arena.settings.remote_inference.lease_seconds) if self.gateway.remote else self.arena.settings.lease_seconds
            await asyncio.sleep(lease / 3)

    def has_timely_action(self):
        record = self.arena.get_game(self.game_id)
        if record["status"] != "running":
            return False
        colour = game.side(game.board_of(record))
        deadline = record["anchor"] + record["remaining"][colour]
        return any(
            entry == record[colour]
            and payload.get("type") == "action"
            and payload.get("action") in ("move", "resign")
            and payload.get("position_version") == record["version"] == version
            and record["anchor"] <= at < deadline
            for entry, payload, at, version, _ in self.pending_receipts.values()
        )

    async def reader(self, entry, session):
        try:
            while True:
                payload, at = await session.read()
                boundary = self.arena.get_game(self.game_id)
                receipt = uid("receipt")
                self.pending_receipts[receipt] = (
                    entry,
                    payload,
                    at,
                    boundary["version"],
                    game.side(game.board_of(boundary)),
                )
                await self.inbox.put(
                    (
                        receipt,
                        entry,
                        payload,
                        at,
                        boundary["version"],
                        game.side(game.board_of(boundary)),
                    )
                )
        except Exception as exc:
            logging.getLogger(__name__).exception("Harness/runner failure game=%s", self.game_id)
            await self.inbox.put(
                (
                    None,
                    entry,
                    {"type": "process_failure", "reason": type(exc).__name__},
                    self.arena.now(),
                    None,
                    None,
                )
            )

    async def broadcast(self):
        record = self.arena.get_game(self.game_id)
        observation = game.observe(record, self.arena.now())
        for session in self.sessions.values():
            await session.send(observation)

    async def pause(self, reason):
        async with self.lock:
            record = self.arena.get_game(self.game_id)
            if record["status"] == "suspended":
                return
            if record["status"] != "running":
                raise ValueError("Only a running game can be suspended")
            try:
                # Stop both process trees first; cancellation then settles the authoritative clock.
                for session in self.sessions.values():
                    await session.pause()
                with self.arena.store.transaction() as tx:
                    record = tx.get("game", self.game_id)
                    game.suspend(record, self.arena.now(), reason)
                    tx.put("game", self.game_id, record)
                    tx.append(
                        "game_suspended",
                        self.game_id,
                        {"reason": reason, "barrier": record["barrier"]},
                        "operator",
                    )
                try:
                    await self.gateway.cancel_game(self.game_id, "organizer_suspension")
                except httpx.TransportError:
                    if self.gateway.remote:
                        return
                    raise
                if self.gateway.remote:
                    try:
                        await self.gateway.remote.suspend(self.game_id)
                    except httpx.TransportError:
                        # Preserve the suspended local pair until reconnection establishes the barrier.
                        return
                for session in self.sessions.values():
                    await session.send(
                        {"type": "suspend", "reason": reason, "barrier": record["barrier"]}
                    )
            except Exception:
                self.arena.invalidate(self.game_id, "failed_suspension_barrier")
                for session in self.sessions.values():
                    await session.kill()
                raise

    async def resume(self):
        async with self.lock:
            record = self.arena.get_game(self.game_id)
            if record["status"] != "suspended":
                raise ValueError("Game is not suspended")
            if self.gateway.remote:
                try:
                    # Reconnection must establish the remote barrier before resuming either side.
                    await self.gateway.remote.suspend(self.game_id)
                    await self.gateway.remote.resume(self.game_id)
                except RemoteLost:
                    self.arena.invalidate(self.game_id, "remote_worker_lost")
                    raise
            for session in self.sessions.values():
                await self.gateway.warm_for_game(session.entry, self.game_id)
                if session.process.returncode is not None:
                    raise RuntimeError("Harness state was lost")
            try:
                for session in self.sessions.values():
                    await session.send({"type": "resume", "barrier": record["barrier"]})
                    await session.resume()
                with self.arena.store.transaction() as tx:
                    record = tx.get("game", self.game_id)
                    game.resume(record, self.arena.now())
                    tx.put("game", self.game_id, record)
                    tx.append("game_resumed", self.game_id, {}, "operator")
                await self.broadcast()
            except Exception:
                self.arena.invalidate(self.game_id, "failed_resume_barrier")
                for session in self.sessions.values():
                    await session.kill()
                raise

    async def run(self):
        settings = self.arena.settings
        self.lease_task = asyncio.create_task(self.renew_lease())
        try:
            pair = await self.gateway.prepare_game(self.claim["game"], [s.entry for s in self.sessions.values()])
            if pair:
                with self.arena.store.transaction() as tx:
                    record = tx.get("game", self.game_id)
                    record["remote_workers"] = {key: pair[key] for key in (
                        "attempt_id", "profile_digest", "loading_seconds", "rehearsed")}
                    record["remote_workers"]["count"] = len(pair["workers"])
                    tx.put("game", self.game_id, record)
            for entry, session in self.sessions.items():
                await self.gateway.warm_for_game(session.entry, self.game_id)
                if session.entry["harness"] == "docker":
                    with self.arena.store.transaction() as tx:
                        record = tx.get("game", self.game_id)
                        record.setdefault("harness_containers", {})[entry] = session.name
                        tx.put("game", self.game_id, record)
                await session.start()
                await session.send(
                    {
                        "type": "initialize",
                        "protocol": "chess.v1",
                        "game_id": self.game_id,
                        "attempt_id": self.claim["game"]["attempt_id"],
                        "entry_id": entry,
                        "colour": "white" if entry == self.claim["game"]["white"] else "black",
                        "harness_config": session.entry.get("harness_config", {}),
                        "limits": {
                            "message_bytes": settings.message_bytes,
                            "output_tokens": None,
                            "context_tokens": session.entry["model"]["context_tokens"],
                            "invalid_limit": settings.invalid_limit,
                        },
                        "inference": inference_capabilities(session.entry["model"]),
                    }
                )
                ready, _ = await asyncio.wait_for(session.read(), timeout=settings.startup_seconds)
                if ready.get("type") != "ready" or ready.get("protocol") != "chess.v1":
                    raise RuntimeError("Protocol handshake failed")
            self.arena.start(self.game_id, self.claim["game"]["worker"])
            self.reader_tasks = [
                asyncio.create_task(self.reader(e, s)) for e, s in self.sessions.items()
            ]
            await self.broadcast()
            while True:
                record = self.arena.get_game(self.game_id)
                if record["status"] in ("ended", "invalid"):
                    break
                try:
                    (
                        receipt,
                        entry,
                        payload,
                        received_at,
                        received_version,
                        received_side,
                    ) = await asyncio.wait_for(self.inbox.get(), timeout=0.05)
                except TimeoutError:
                    continue
                async with self.lock:
                    self.pending_receipts.pop(receipt, None)
                    record = self.arena.get_game(self.game_id)
                    if record["status"] == "suspended":
                        # Output buffered before the barrier is discarded; no latent action on resume.
                        continue
                    if payload.get("type") == "process_failure":
                        with self.arena.store.transaction() as tx:
                            current = tx.get("game", self.game_id)
                            if current["status"] == "running":
                                current["remaining"] = game.balances(current, received_at)
                                game.win(
                                    current,
                                    "black" if entry == current["white"] else "white",
                                    "harness_failure",
                                )
                                tx.put("game", self.game_id, current)
                        continue
                    if payload.get("type") != "action":
                        payload = {
                            "action_id": uid("malformed"),
                            "game_id": record["id"],
                            "attempt_id": record["attempt_id"],
                            "position_version": record["version"],
                            "action": "malformed",
                        }
                    response = self.arena.action(
                        self.game_id, entry, payload, received_at, received_version, received_side
                    )
                    await self.sessions[entry].send(
                        {
                            "type": "action_response",
                            "action_id": payload.get("action_id"),
                            **response,
                        }
                    )
                    if response["accepted"]:
                        await self.broadcast()
                    else:
                        await self.sessions[entry].send(
                            game.observe(self.arena.get_game(self.game_id), self.arena.now())
                        )
            record = self.arena.get_game(self.game_id)
            await self.gateway.cancel_game(self.game_id, "game_ended")
            if record["status"] == "ended":
                for session in self.sessions.values():
                    with contextlib.suppress(Exception):
                        await session.send(
                            {**game.observe(record, self.arena.now()), "type": "game_ended"}
                        )
                self.arena.complete(self.game_id, record["worker"])
        except asyncio.CancelledError:
            with contextlib.suppress(ValueError):
                self.arena.invalidate(self.game_id, "runner_shutdown")
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Harness/runner failure game=%s", self.game_id)
            with contextlib.suppress(ValueError):
                self.arena.invalidate(self.game_id, "runner_infrastructure:" + type(exc).__name__)
        finally:
            cleanup = asyncio.create_task(self.cleanup())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                # Shutdown can race with an already accepted result and cancel this
                # task while it is closing harnesses. Complete paired cleanup first.
                await cleanup
                raise

    async def cleanup(self):
        self.lease_task.cancel()
        await asyncio.gather(self.lease_task, return_exceptions=True)
        with contextlib.suppress(Exception):
            await self.gateway.cancel_game(self.game_id, "runner_closed")
        for task in self.reader_tasks:
            task.cancel()
        await asyncio.gather(*self.reader_tasks, return_exceptions=True)
        for session in self.sessions.values():
            await session.close()
        with contextlib.suppress(Exception):
            await self.gateway.release_game(self.game_id)
        with self.arena.store.transaction() as tx:
            record = tx.get("game", self.game_id)
            record["harness_diagnostics"] = {
                entry: {
                    "stderr": session.logs.decode("utf-8", errors="replace"),
                    "exit_code": session.process.returncode if session.process else None,
                }
                for entry, session in self.sessions.items()
            }
            tx.put("game", self.game_id, record)


class Runner:
    def __init__(self, arena, gateway):
        self.arena, self.gateway = arena, gateway
        self.controllers, self.tasks, self.running = {}, {}, {}
        self.socket_server, self.socket_task = None, None
        self.socket_dir = None
        self.failure_tasks = set()
        self.socket_volume = self.bridge_name = None
        self.bridge_server = self.bridge_task = None
        self.gateway.on_service_failure = self.service_failure

    def service_failure(self, game_id):
        if game_id not in self.running:
            return

        async def stop_pair():
            active = self.running.get(game_id)
            if active and self.arena.get_game(game_id)["status"] == "running":
                with contextlib.suppress(Exception):
                    await active.pause("organizer_inference_failure")

        task = asyncio.create_task(stop_pair())
        self.failure_tasks.add(task)
        task.add_done_callback(self.failure_tasks.discard)

    async def start(self):
        from .api import gateway_app

        # Only remove exact containers previously owned by this event database.
        # A crash can lose runner memory while the Docker daemon keeps them alive.
        with self.arena.store.transaction() as tx:
            stale = [
                name
                for record in tx.all("game")
                if record["boot_id"] != self.arena.boot_id
                for name in record.get("harness_containers", {}).values()
            ]
        for name in stale:
            proc = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "--force",
                "--",
                name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=10)
        # Short path avoids the platform's Unix-domain socket path-length limit.
        self.socket_dir = tempfile.mkdtemp(prefix="chess-gw-", dir="/tmp")
        Path(self.socket_dir).chmod(0o755)
        path = str(Path(self.socket_dir) / "gateway.sock")
        self.socket_server = uvicorn.Server(
            uvicorn.Config(
                gateway_app(self.arena, self.gateway),
                uds=path,
                lifespan="off",
                log_level="warning",
                access_log=False,
            )
        )
        self.socket_task = asyncio.create_task(self.socket_server.serve())
        for _ in range(200):
            if self.socket_server.started:
                Path(path).chmod(0o666)
                if self.arena.settings.docker_gateway_bridge_image:
                    await self.start_docker_bridge()
                return
            if self.socket_task.done():
                raise RuntimeError("Inference socket server failed")
            await asyncio.sleep(0.01)
        raise RuntimeError("Inference socket startup timed out")

    async def docker(self, *arguments):
        process = await asyncio.create_subprocess_exec("docker", *arguments, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        output, error = await asyncio.wait_for(process.communicate(), timeout=30)
        if process.returncode:
            raise RuntimeError("Docker gateway operation failed: " + error.decode()[:256])
        return output.decode().strip()

    async def start_docker_bridge(self):
        from .api import gateway_app

        with self.arena.store.transaction() as tx:
            stale = tx.all("gateway_bridge")
        for old in stale:
            with contextlib.suppress(Exception):
                await self.docker("rm", "--force", old["container"])
            with contextlib.suppress(Exception):
                await self.docker("volume", "rm", old["volume"])
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        port = listener.getsockname()[1]
        self.bridge_server = uvicorn.Server(uvicorn.Config(gateway_app(self.arena, self.gateway), lifespan="off", log_level="warning", access_log=False))
        self.bridge_task = asyncio.create_task(self.bridge_server.serve(sockets=[listener]))
        for _ in range(200):
            if self.bridge_server.started:
                break
            if self.bridge_task.done():
                raise RuntimeError("Mac TCP gateway startup failed")
            await asyncio.sleep(0.01)
        else:
            raise TimeoutError("Mac TCP gateway startup timed out")
        self.socket_volume, self.bridge_name = uid("chess-gw"), uid("chess-bridge")
        with self.arena.store.transaction() as tx:
            tx.put("gateway_bridge", "current", {"container": self.bridge_name, "volume": self.socket_volume})
        await self.docker("volume", "create", self.socket_volume)
        await self.docker("run", "--detach", "--name", self.bridge_name, "--read-only", "--cap-drop=ALL",
                          "--security-opt=no-new-privileges:true", "--memory=96m", "--cpus=0.25",
                          "--pids-limit=64", "--log-driver=none", "--mount",
                          f"type=volume,src={self.socket_volume},dst=/run/inference",
                          "-e", f"CHESS_GATEWAY_PORT={port}", self.arena.settings.docker_gateway_bridge_image)
        for _ in range(100):
            try:
                await self.docker("exec", self.bridge_name, "python", "-c",
                                  "import os; assert os.path.exists('/run/inference/gateway.sock')")
                return
            except RuntimeError:
                await asyncio.sleep(0.1)
        raise TimeoutError("Linux gateway socket bridge startup failed")

    def run_tournament(self, tournament_id):
        if tournament_id in self.controllers and not self.controllers[tournament_id].done():
            return
        self.controllers[tournament_id] = asyncio.create_task(self.controller(tournament_id))

    async def controller(self, tournament_id):
        while True:
            with self.arena.store.transaction() as tx:
                tree = tx.get("tournament", tournament_id)
            if tree["status"] == "completed":
                return
            ready = [m for m in tree["matches"] if m["status"] == "ready"]
            for match in ready:
                try:
                    claim = self.arena.claim(tournament_id, match["id"], uid("worker"))
                except ValueError:
                    continue
                gid = claim["game"]["id"]
                with self.arena.store.transaction() as tx:
                    entries = {e: tx.get("entry", e) for e in claim["credentials"]}
                sessions = {
                    e: Session(self.arena, entries[e], token, self.socket_dir, self.socket_volume)
                    for e, token in claim["credentials"].items()
                }
                active = ActiveGame(self.arena, self.gateway, claim, sessions)
                self.running[gid] = active
                task = asyncio.create_task(active.run())
                self.tasks[gid] = task
                task.add_done_callback(
                    lambda _, game_id=gid: (
                        self.running.pop(game_id, None),
                        self.tasks.pop(game_id, None),
                    )
                )
            if not ready and not any(m["status"] == "active" for m in tree["matches"]):
                return  # Held matches require a visible operator decision.
            await asyncio.sleep(0.1)

    async def close(self):
        for task in list(self.failure_tasks):
            task.cancel()
        await asyncio.gather(*list(self.failure_tasks), return_exceptions=True)
        for task in list(self.controllers.values()) + list(self.tasks.values()):
            task.cancel()
        await asyncio.gather(
            *list(self.controllers.values()), *list(self.tasks.values()), return_exceptions=True
        )
        if self.socket_server:
            self.socket_server.should_exit = True
            await self.socket_task
        if self.bridge_name:
            with contextlib.suppress(Exception):
                await self.docker("rm", "--force", self.bridge_name)
        if self.socket_volume:
            with contextlib.suppress(Exception):
                await self.docker("volume", "rm", self.socket_volume)
        if self.bridge_server:
            self.bridge_server.should_exit = True
            await self.bridge_task
        if self.socket_dir:
            import shutil

            shutil.rmtree(self.socket_dir, ignore_errors=True)
