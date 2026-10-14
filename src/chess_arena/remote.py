"""Private organizer control transport; never exposed through the harness socket."""

import asyncio
import os
from urllib.parse import quote

import httpx

from .runpod_manager import model_identity


class RemoteLost(RuntimeError):
    pass


class RemoteClient:
    def __init__(self, settings):
        self.settings = settings
        self.config = settings.remote_inference
        token = os.environ.get(self.config.token_env)
        if not token:
            raise ValueError(f"Set {self.config.token_env} for the private RunPod manager")
        self.client = httpx.AsyncClient(
            base_url=self.config.manager_url, headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(None, connect=self.config.control_seconds), trust_env=False,
            # Cancellation closes in-flight responses. Do not retain HTTP sockets across
            # these barriers; the long-lived SSH transport still carries fresh channels.
            limits=httpx.Limits(max_keepalive_connections=0),
        )
        self.games = {}

    async def control(self, method, path, **kwargs):
        response = await self.client.request(method, path, timeout=self.config.control_seconds, **kwargs)
        if response.status_code == 410:
            raise RemoteLost("RunPod worker state was lost")
        response.raise_for_status()
        return response.json()

    async def prepare(self, record, entries):
        attempt = record["attempt_id"]
        self.games[record["id"]] = {"attempt_id": attempt, "workers": {}}
        players = []
        for entry in entries:
            model = self.settings.models[entry["model_id"]]
            if entry["model"] != model.model_dump():
                raise ValueError("Frozen registry mismatch during remote allocation")
            adapter = entry.get("adapter")
            if adapter and not adapter.get("remote_artifact"):
                raise ValueError("Upload and validate the frozen adapter before playing")
            players.append({"entry_id": entry["id"], "model_id": entry["model_id"],
                            "identity": model_identity(model),
                            "adapter_artifact": adapter.get("remote_artifact") if adapter else None,
                            "adapter_source": adapter["digest"] if adapter else None,
                            "adapter_config": adapter["config_digest"] if adapter else None})
        status = await self.control("GET", "/v1/status")
        if self.settings.active_matches > status["max_concurrent_matches"]:
            raise ValueError("Local match concurrency exceeds the RunPod profile")
        if self.config.profile_digest and status["profile_digest"] != self.config.profile_digest:
            raise ValueError("GPU profile differs from the frozen local configuration")
        if self.settings.mode == "official" and not status["rehearsed"]:
            raise ValueError("RunPod GPU profile has not passed rehearsal")
        if self.config.lease_seconds != status["lease_seconds"]:
            raise ValueError("Local and RunPod worker leases differ")
        async with asyncio.timeout(self.config.startup_seconds):
            while True:
                response = await self.client.post("/v1/attempts", json={
                    "attempt_id": attempt, "players": players,
                    "profile_digest": self.config.profile_digest,
                })
                if response.status_code != 409:
                    response.raise_for_status()
                    pair = response.json()
                    if set(pair["workers"]) != {e["id"] for e in entries} or pair["state"] != "running":
                        raise RemoteLost("RunPod did not allocate the complete player pair")
                    self.games[record["id"]] = pair
                    return pair
                await asyncio.sleep(0.25)  # Capacity waits happen before clocks and harness startup.

    async def renew(self, game_id):
        pair = self.games.get(game_id)
        if pair and pair["workers"]:
            return await self.control("POST", f"/v1/attempts/{quote(pair['attempt_id'], safe='')}/renew")

    async def suspend(self, game_id):
        pair = self.games[game_id]
        return await self.control("POST", f"/v1/attempts/{quote(pair['attempt_id'], safe='')}/suspend")

    async def resume(self, game_id):
        pair = self.games[game_id]
        return await self.control("POST", f"/v1/attempts/{quote(pair['attempt_id'], safe='')}/resume")

    async def release(self, game_id):
        pair = self.games.pop(game_id, None)
        if pair:
            await self.control("DELETE", f"/v1/attempts/{quote(pair['attempt_id'], safe='')}")

    async def call(self, game_id, entry_id, request_id, path, body):
        pair = self.games.get(game_id)
        if not pair or entry_id not in pair["workers"]:
            raise RemoteLost("No dedicated worker for this game and entry")
        response = await self.client.post(f"/v1/workers/{pair['workers'][entry_id]}/call", json={
            "attempt_id": pair["attempt_id"], "entry_id": entry_id,
            "request_id": request_id, "path": path, "body": body,
        })
        if response.status_code == 410:
            raise RemoteLost("Dedicated RunPod worker was lost")
        response.raise_for_status()
        return response.json()

    async def cancel(self, game_id, request_id):
        pair = self.games.get(game_id)
        if pair and pair["workers"]:
            return await self.control("DELETE", f"/v1/attempts/{quote(pair['attempt_id'], safe='')}/requests/{quote(request_id, safe='')}")

    async def upload(self, artifact_id, bundle):
        cached = await self.client.get(f"/v1/adapters/{artifact_id}", timeout=self.config.startup_seconds)
        if cached.status_code == 200:
            if cached.json()["artifact_id"] != artifact_id:
                raise ValueError("Cached artifact acknowledgement mismatch")
            return
        if cached.status_code != 404:
            cached.raise_for_status()
        # Stream from disk so a large adapter does not become one buffered request.
        async def chunks():
            with open(bundle, "rb") as source:
                while chunk := source.read(1024 * 1024):
                    yield chunk
        response = await self.client.put(f"/v1/adapters/{artifact_id}", content=chunks(),
                                         headers={"Content-Type": "application/zip"},
                                         timeout=self.config.startup_seconds)
        response.raise_for_status()
        if response.json()["artifact_id"] != artifact_id:
            raise ValueError("Uploaded artifact acknowledgement mismatch")

    async def close(self):
        await self.client.aclose()
