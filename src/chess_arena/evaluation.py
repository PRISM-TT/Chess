"""Small reproducible local batch and a provisional opponent-pool Elo estimate."""

import asyncio
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from . import game
from .comparison import run_comparison


def estimate_elo(results):
    """Fit logistic expected scores against the API's uncalibrated anchors."""
    samples = [(r["anchor"], r["score"]) for r in results if r.get("score") is not None]
    if not samples:
        return {"estimate": None, "reason": "No rated games"}

    def expected(rating, anchor):
        return 1 / (1 + math.exp(max(-700, min(700, (anchor - rating) * math.log(10) / 400))))

    def solve(function, target, low=-10000, high=10000):
        for _ in range(100):
            midpoint = (low + high) / 2
            if function(midpoint) < target:
                low = midpoint
            else:
                high = midpoint
        return (low + high) / 2

    score = sum(s for _, s in samples)
    output = {"scale": "Stockfish API provisional internal anchors; not human/FIDE Elo",
              "games": len(samples), "score": score,
              "wins": sum(s == 1 for _, s in samples),
              "draws": sum(s == 0.5 for _, s in samples),
              "losses": sum(s == 0 for _, s in samples)}
    if score == 0:
        # One-sided bound under the logistic Bernoulli score model and fixed anchors.
        bound = solve(lambda r: -math.prod(1 - expected(r, a) for a, _ in samples), -0.05)
        return output | {"estimate": None, "upper_95": round(bound), "reason": "All losses; no finite maximum-likelihood estimate"}
    if score == len(samples):
        bound = solve(lambda r: math.prod(expected(r, a) for a, _ in samples), 0.05)
        return output | {"estimate": None, "lower_95": round(bound), "reason": "All wins; no finite maximum-likelihood estimate"}
    rating = solve(lambda r: sum(expected(r, a) for a, _ in samples), score)

    def likelihood(r):
        total = 0
        for a, s in samples:
            p = max(1e-15, min(1 - 1e-15, expected(r, a)))
            total += s * math.log(p) + (1 - s) * math.log1p(-p)
        return total

    cutoff = likelihood(rating) - 1.920729
    lower = solve(likelihood, cutoff, high=rating)
    upper = solve(lambda r: -likelihood(r), -cutoff, low=rating)
    return output | {"estimate": round(rating), "approximate_95_interval": [round(lower), round(upper)],
                     "interval_method": "Logistic expected-score profile likelihood; draws count as half; small-sample approximation"}


async def run_evaluation(app, *, harness_path, stockfish_url, stockfish_token,
                         model_id, colour="white", level=10, seconds=180):
    arena, runner = app.state.arena, app.state.runner
    root = Path(harness_path).resolve()
    config = json.loads((root / "submission.json").read_text()).get("harness_config", {})
    files = [root / "agent.py", root / "search.py", root / "native/src/search.cpp"]
    summary = {
        "status": "running", "stage": "self-play", "started_at": time.time(),
        "model_id": model_id, "model": arena.settings.models[model_id].model_dump(),
        "harness_path": str(root), "harness_config": config,
        "harness_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest(),
        "harness_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "time_control": {"white": seconds, "black": seconds, "increment": 0},
        "stockfish_levels": [3, 5, 7], "selfplay_games": [], "stockfish_games": [],
        "rating_note": "Model plus native-search harness. Opponent anchors are provisional. Self-play excluded from Elo fit.",
    }
    report = Path("reports/horizon-evaluation.json")
    report.parent.mkdir(exist_ok=True)

    def publish():
        summary["elo"] = estimate_elo(summary["stockfish_games"])
        with arena.store.transaction() as tx:
            tx.put("meta", "evaluation", summary)
        report.write_text(json.dumps(summary, indent=2) + "\n")

    try:
        publish()
        entries = []
        for label in ("A", "B"):
            entry = arena.demo_entry(arena.create_team(f"Horizon self-play {label}")["id"], model=model_id, harness="local")
            entry.update(local_path=str(root), harness_config=config)
            with arena.store.transaction() as tx:
                tx.put("entry", entry["id"], entry)
            entries.append(entry["id"])
        tree = arena.create_tournament(entries, seed=20261009)
        summary["selfplay_tournament"] = tree["id"]
        runner.run_tournament(tree["id"])
        while True:
            with arena.store.transaction() as tx:
                tree = tx.get("tournament", tree["id"])
                records = [g for g in tx.all("game") if g.get("tournament_id") == tree["id"]]
            summary["selfplay_games"] = [{"id": g["id"], "status": g["status"], "result": g["result"],
                                           "reason": g["reason"], "plies": len(g["moves"])} for g in records]
            publish()
            if tree["status"] == "completed":
                for record in records:
                    Path(f"reports/{record['id']}.pgn").write_text(game.pgn(record))
                break
            if any(m["status"] == "held" for m in tree["matches"]):
                raise RuntimeError("Self-play infrastructure attempt held")
            await asyncio.sleep(0.5)
        summary["stage"] = "Stockfish"
        publish()
        for opponent_level in summary["stockfish_levels"]:
            summary["current_level"] = opponent_level
            publish()

            async def play(side, opponent_level=opponent_level):
                result = await run_comparison(
                    app, harness_path=str(root), stockfish_url=stockfish_url,
                    stockfish_token=stockfish_token, model_id=model_id,
                    colour=side, level=opponent_level, seconds=seconds,
                )
                snapshot = result["session"]
                score = None
                if snapshot["status"] == "ended":
                    score = 0.5 if snapshot["result"] == "1/2-1/2" else float(
                        snapshot["result"] == ("1-0" if side == "white" else "0-1")
                    )
                summary["stockfish_games"].append({
                    "game_id": result["game_id"], "session_id": snapshot["id"],
                    "colour": side, "level": opponent_level,
                    "anchor": snapshot["opponent"]["rating_anchor"], "score": score,
                    "result": snapshot["result"], "reason": snapshot["reason"],
                    "plies": len(snapshot["moves"]), "profile": snapshot["opponent"],
                    "rating_update": snapshot.get("rating_update"),
                })
                publish()

            tasks = [asyncio.create_task(play(side)) for side in ("white", "black")]
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        summary.update(status="completed", stage="completed", finished_at=time.time())
        publish()
        print(f"Evaluation completed: {json.dumps(summary['elo'])}", flush=True)
    except BaseException as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        publish()
        raise
