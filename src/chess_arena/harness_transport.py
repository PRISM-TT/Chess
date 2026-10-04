"""Internal rehearsal transport; exercises the organizer gateway contract."""

import os
import time

import httpx


class InferenceClient:
    def __init__(self, token=None, url=None, socket=None):
        self.token = token or os.environ["CHESS_INFERENCE_TOKEN"]
        socket = socket or os.environ.get("CHESS_INFERENCE_SOCKET")
        self.client = httpx.Client(
            base_url=url or os.environ.get("CHESS_INFERENCE_URL", "http://gateway"),
            transport=httpx.HTTPTransport(uds=socket) if socket else None,
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=10,
            trust_env=False,
        )

    def submit(self, observation, messages, **controls):
        response = self.client.post(
            "/v1/inference",
            json={
                "game_id": observation["game_id"],
                "attempt_id": observation["attempt_id"],
                "position_version": observation["position_version"],
                "messages": messages,
                **controls,
            },
        )
        response.raise_for_status()
        return response.json()["request_id"]

    def read(self, request_id):
        response = self.client.get(f"/v1/inference/{request_id}")
        response.raise_for_status()
        return response.json()

    def cancel(self, request_id):
        response = self.client.delete(f"/v1/inference/{request_id}")
        response.raise_for_status()

    def wait(self, request_id, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            trace = self.read(request_id)
            if trace["status"] in ("completed", "failed", "cancelled"):
                return trace
            time.sleep(0.03)
        self.cancel(request_id)
        raise TimeoutError("Inference timed out")

    def close(self):
        self.client.close()


def move_action(observation, uci, action_id, request_id):
    return {
        "type": "action",
        "game_id": observation["game_id"],
        "attempt_id": observation["attempt_id"],
        "position_version": observation["position_version"],
        "action_id": action_id,
        "action": "move",
        "uci": uci,
        "evidence": {"request_id": request_id},
    }
