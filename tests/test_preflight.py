import importlib.util
from pathlib import Path

import httpx

from chess_arena.config import LlamaAdapter, Model, Settings
from chess_arena.inference import GenerationResult

spec = importlib.util.spec_from_file_location("runpod_preflight", Path(__file__).resolve().parents[1] / "deploy/runpod/preflight.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def settings():
    return Settings(models={
        name: Model(checkpoint=f"/{name}.gguf", revision="a" * 64, tokenizer_revision="a" * 64, served_name=name, backend="llamacpp", url=f"http://{name}", runtime_version="f" * 40)
        for name in ("horizon", "qwen", "nemotron", "gemma")
    })


def fake_gateway(monkeypatch, *, failed_adapter=False, wrong_worker=False, build_info="b1-fffffff"):
    calls = []

    class Gateway:
        def __init__(self, arena):
            def handler(request):
                name = request.url.host
                return httpx.Response(200, json={"model_path": f"/{name}.gguf", "model_alias": "wrong" if wrong_worker else name, "build_info": build_info})
            self.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        async def generate(self, trace):
            assert trace["generation_constraints"] == {"grammar": 'root ::= "0"'}
            assert trace["effective_reasoning_budget_tokens"] == 0
            calls.append((trace["model_id"], trace["adapter"]))
            if failed_adapter and trace["adapter"]:
                raise ValueError("Wrong loaded adapter slot")
            return GenerationResult("0", {"prompt_tokens": 1, "completion_tokens": 1}, "stop")

        async def close(self):
            await self.client.aclose()

    monkeypatch.setattr(preflight, "Gateway", Gateway)
    monkeypatch.setattr(preflight, "llama_worker_command", lambda *args: None)
    return calls


async def test_missing_adapters_never_certify_readiness(monkeypatch):
    fake_gateway(monkeypatch)
    result = await preflight.check(settings(), "/runtime")
    assert result["base_serving_ready"] and not result["adapter_serving_ready"]
    assert all(r["adapter_status"] == "not_configured" for r in result["models"].values())


async def test_loaded_base_identity_mismatch_fails_closed(monkeypatch):
    calls = fake_gateway(monkeypatch, wrong_worker=True)
    result = await preflight.check(settings(), "/runtime")
    assert not result["base_serving_ready"] and not calls


async def test_every_adapter_is_probed_with_concurrent_and_later_base_requests(monkeypatch):
    calls = fake_gateway(monkeypatch)
    registry = settings()
    for model in registry.models.values():
        model.llama_adapters = {"participant": LlamaAdapter(slot=0, path="/artifacts/adapter.gguf", sha256="b" * 64, source_digest="c" * 64)}
    result = await preflight.check(registry, "/runtime")
    assert result["adapter_serving_ready"]
    assert len(calls) == 16
    assert sum(adapter is not None for _, adapter in calls) == 4
    assert all(r["adapters"]["participant"]["base_after"]["passed"] for r in result["models"].values())


async def test_adapter_failure_does_not_certify_base_fallback(monkeypatch):
    fake_gateway(monkeypatch, failed_adapter=True)
    registry = settings()
    registry.models["horizon"].llama_adapters = {"participant": LlamaAdapter(slot=0, path="/artifacts/adapter.gguf", sha256="b" * 64, source_digest="c" * 64)}
    result = await preflight.check(registry, "/runtime")
    assert not result["adapter_serving_ready"]
    assert result["models"]["horizon"]["error"]["reason"] == "Wrong loaded adapter slot"


async def test_patched_runtime_identity_is_accepted_without_dropping_revision_check(monkeypatch):
    fake_gateway(monkeypatch)
    registry = settings()
    for model in registry.models.values():
        model.runtime_version += "+k2-end-tags-v1"
    assert (await preflight.check(registry, "/runtime"))["base_serving_ready"]


async def test_native_git_abbreviation_length_can_vary(monkeypatch):
    fake_gateway(monkeypatch, build_info="b1-ffffffff")
    assert (await preflight.check(settings(), "/runtime"))["base_serving_ready"]
    fake_gateway(monkeypatch, build_info="b1-unknown")
    assert not (await preflight.check(settings(), "/runtime"))["base_serving_ready"]
