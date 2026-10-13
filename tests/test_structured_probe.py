import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

spec = importlib.util.spec_from_file_location(
    "structured_probe", Path(__file__).resolve().parents[1] / "deploy/runpod/probe_structured_reasoning.py"
)
probe_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe_module)


@pytest.mark.parametrize("content,reasoning,expected", [
    ('"e2e4"', "Compare e2e4 and d2d4", True),
    ('"g1f3"', "Compare e2e4 and d2d4", False),
    ('{"uci":"e2e4"}', "Compare candidates", False),
    ('<think>e2e4', "", False),
])
def test_probe_requires_completed_schema_content_instead_of_permissive_decoding(content, reasoning, expected):
    def respond(request):
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["schema"]["enum"] == ["e2e4", "d2d4"]
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 30},
        })

    model = SimpleNamespace(served_name="base", url="http://worker")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = probe_module.probe(client, model, probe_module.cases()[1], "medium", 128, 96, 10)
    assert result["passed"] is expected


def test_zero_budget_probe_explicitly_disables_thinking():
    def respond(request):
        body = json.loads(request.content)
        assert body["reasoning_effort"] == "none"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["reasoning_budget_tokens"] == -1
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '"e2e4"', "reasoning_content": ""}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 7},
        })

    model = SimpleNamespace(served_name="base", url="http://worker")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = probe_module.probe(client, model, probe_module.cases()[0], "high", 128, 0, 10)
    assert result["passed"] and result["effective_effort"] == "none"
