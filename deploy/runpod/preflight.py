"""Fail-closed checks for the running GGUF registry; never certifies conversion."""

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

from chess_arena.config import Settings
from chess_arena.inference import (
    Gateway,
    Request,
    response_controls,
    selection_diagnostics,
)
from chess_arena.workers import llama_worker_command


async def probe(gateway, settings, model_id, adapter=None):
    model = settings.models[model_id]
    request = Request(
        game_id="organizer-preflight", attempt_id="organizer-preflight", position_version=0,
        messages=[{"role": "user", "content": "Select index 0 from this list: 0=e2e4. Reply with exactly 0, no explanation."}],
        max_tokens=64, temperature=0, decoding="candidate_index", candidates=["e2e4"], reasoning_effort="none",
        response_format={"type": "json_schema", "json_schema": {
            "name": "preflight", "strict": True, "schema": {"type": "integer", "enum": [0]},
        }},
    )
    trace = {"model_id": model_id, "model": model.model_dump(), "adapter": adapter, "request": request.model_dump(), "target_fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}
    trace["output_schema"] = request.response_format["json_schema"]["schema"]
    trace["generation_constraints"] = response_controls(request.response_format, model.backend)
    trace["effective_reasoning_effort"] = "none"
    trace["effective_reasoning_budget_tokens"] = 0
    started = time.monotonic()
    result = await gateway.generate(trace)
    output, usage, finish = result
    diagnostic = selection_diagnostics(output, request.model_dump(), finish, trace["target_fen"])
    return diagnostic | {"output": output, "reasoning_content": result.reasoning_content, "usage": usage, "seconds": time.monotonic() - started, "passed": diagnostic["selection_status"] == "valid"}


async def check(settings, binary):
    gateway = Gateway(SimpleNamespace(settings=settings))
    report = {"scope": "GGUF serving only; original PEFT conversion and participant isolation require separate validation", "models": {}, "adapter_serving_ready": False}
    try:
        for name, model in settings.models.items():
            record = {"base": None, "adapters": {}, "adapter_status": "not_configured"}
            report["models"][name] = record
            try:
                # Verify immutable base/adapter files, confinement, cap and slot order.
                llama_worker_command(settings, name, binary)
                response = await gateway.client.get(model.url.rstrip("/") + "/props")
                response.raise_for_status()
                props = response.json()
                if Path(props["model_path"]).resolve() != Path(model.checkpoint).resolve() or props["model_alias"] != model.served_name:
                    raise ValueError("Running worker base differs from the frozen registry")
                revision = (model.runtime_version or "").removesuffix("+k2-end-tags-v1")
                commit = re.search(r"(?:^|[- ])([0-9a-f]{7,40})$", str(props.get("build_info", "")))
                if not re.fullmatch(r"[0-9a-f]{40}", revision) or not commit or not revision.startswith(commit[1]):
                    raise ValueError("Running llama.cpp build differs from the pinned source revision")
                record["worker"] = {key: props.get(key) for key in ("model_path", "model_alias", "total_slots", "build_info")}
                record["base"] = await probe(gateway, settings, name)
                if model.llama_adapters:
                    record["adapter_status"] = "tested"
                for alias, registered in model.llama_adapters.items():
                    adapter = {"served_name": alias, "digest": registered.source_digest}
                    # Concurrent adapted and base-only requests exercise explicit routing.
                    adapted, base = await asyncio.gather(probe(gateway, settings, name, adapter), probe(gateway, settings, name), return_exceptions=True)
                    for result in (adapted, base):
                        if isinstance(result, Exception):
                            raise result
                    after = await probe(gateway, settings, name)
                    record["adapters"][alias] = {"adapted": adapted, "concurrent_base": base, "base_after": after, "passed": all(x["passed"] for x in (adapted, base, after)), "source_digest": registered.source_digest, "converted_sha256": registered.sha256, "slot": registered.slot}
            except Exception as exc:
                record["error"] = {"type": type(exc).__name__, "reason": str(exc)}
        report["base_serving_ready"] = bool(report["models"]) and all(r["base"] and r["base"]["passed"] and "error" not in r for r in report["models"].values())
        report["adapter_serving_ready"] = report["base_serving_ready"] and all(r["adapters"] and all(a["passed"] for a in r["adapters"].values()) for r in report["models"].values())
    finally:
        await gateway.close()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime-bin", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--base-only", action="store_true", help="Check bases without asserting adapter readiness")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a fresh report path")
    settings = Settings.load(str(args.config))
    if set(settings.models) != {"horizon", "qwen", "nemotron", "gemma"}:
        parser.error("Preflight requires the four approved model IDs")
    report = asyncio.run(check(settings, args.runtime_bin))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    args.report.chmod(0o600)
    ready = report["base_serving_ready"] if args.base_only else report["adapter_serving_ready"]
    print(json.dumps({"report": str(args.report), "base_serving_ready": report["base_serving_ready"], "adapter_serving_ready": report["adapter_serving_ready"]}, indent=2))
    raise SystemExit(0 if ready else 2)


if __name__ == "__main__":
    main()
