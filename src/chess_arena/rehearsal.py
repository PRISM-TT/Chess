"""Internal evaluator rehearsal harness. The model output determines the UCI action.

The input loop stays responsive while inference runs in a worker thread. Pondering,
cancellation, correction and clean shutdown share the same entry-scoped client.
"""

import contextlib
import json
import sys
import threading
import time

from .harness_transport import InferenceClient, move_action
from .store import uid


class Starter:
    def __init__(self):
        self.condition = threading.Condition()
        self.output_lock = threading.Lock()
        self.latest = None
        self.initial = None
        self.suspended = False
        self.closed = False
        self.serial = 0

    def emit(self, event):
        with self.output_lock:
            print(json.dumps(event, separators=(",", ":")), flush=True)

    def input(self, event):
        with self.condition:
            if event.get("type") == "initialize":
                self.initial = event
                self.emit({"type": "ready", "protocol": "chess.v1"})
            elif event.get("type") == "position":
                self.latest = event
                self.serial += 1
            elif event.get("type") == "suspend":
                self.suspended = True
                self.serial += 1
            elif event.get("type") == "resume":
                self.suspended = False
                self.serial += 1
            elif event.get("type") in ("game_ended", "shutdown"):
                self.closed = True
            self.condition.notify_all()

    def worker(self):
        client = InferenceClient()
        completed_serial = -1
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(
                        lambda previous=completed_serial: self.closed
                        or (
                            self.initial
                            and self.latest
                            and not self.suspended
                            and self.serial != previous
                        )
                    )
                    if self.closed:
                        return
                    observation, serial = self.latest, self.serial
                    initial = self.initial
                if observation["status"] != "running":
                    completed_serial = serial
                    continue
                # Both sides may ask for analysis. Only our turn can commit an action.
                messages = [
                    {
                        "role": "system",
                        "content": "You play chess. Select the best legal move. Reply with exactly one UCI move and no explanation. Do not output reasoning.",
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "fen": observation["fen"],
                                "legal_moves": observation["legal_moves"],
                                "clock": observation["clock"],
                            }
                        ),
                    },
                ]
                request_id = None
                try:
                    request_id = client.submit(
                        observation,
                        messages,
                        decoding="uci",
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "chess_move_selection", "strict": True,
                            "schema": {"type": "string", "enum": observation["legal_moves"]},
                        }},
                        max_tokens=min(128, initial["limits"].get("output_tokens") or 128),
                        temperature=0,
                    )
                    while True:
                        with self.condition:
                            stale = self.closed or self.suspended or self.serial != serial
                        if stale:
                            client.cancel(request_id)
                            break
                        trace = client.read(request_id)
                        if trace["status"] == "completed":
                            with self.condition:
                                if self.serial == serial and not self.suspended and not self.closed:
                                    if observation["side_to_move"] == initial["colour"]:
                                        # Ambiguous/illegal output is sent to the controller for bounded correction.
                                        self.emit(
                                            move_action(
                                                observation,
                                                trace.get("selected_move") or "invalid",
                                                uid("action"),
                                                request_id,
                                            )
                                        )
                            break
                        if trace["status"] in ("failed", "cancelled"):
                            break
                        time.sleep(0.02)
                    completed_serial = serial
                except Exception as exc:
                    print(f"inference error: {type(exc).__name__}", file=sys.stderr, flush=True)
                    if request_id:
                        with contextlib.suppress(Exception):
                            client.cancel(request_id)
                    time.sleep(0.1)
        finally:
            client.close()

    def run(self):
        worker = threading.Thread(target=self.worker, daemon=True)
        worker.start()
        try:
            for line in sys.stdin:
                self.input(json.loads(line))
                if self.closed:
                    break
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify_all()
            worker.join(timeout=2)


if __name__ == "__main__":
    Starter().run()
