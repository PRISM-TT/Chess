"""Launch pinned, organizer-owned INT4 vLLM workers with registered rank-31 adapters."""

import importlib.metadata
import sys
from pathlib import Path
from urllib.parse import urlparse


def worker_command(settings, model_id, entries):
    if model_id not in settings.models:
        raise ValueError("Unknown approved model")
    model = settings.models[model_id]
    if model.backend != "vllm" or model.weight_bits != 4:
        raise ValueError("This launcher serves approved INT4 vLLM models")
    if not model.gpu_memory_utilization or not model.runtime_version:
        raise ValueError("Set the measured residency share and pinned vLLM version")
    if not settings.adapter_dtype:
        raise ValueError("Set the prescribed adapter dtype")
    endpoint = urlparse(model.url)
    if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("Model workers must bind the single evaluation host's loopback interface")
    if model.quantization not in ("awq", "gptq", "gptq_marlin", "awq_marlin", "bitsandbytes"):
        raise ValueError("Select and rehearse an explicit INT4 quantization format")
    lora_dtype = {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}.get(
        settings.adapter_dtype
    )
    if not lora_dtype:
        raise ValueError("Unsupported adapter dtype")
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(endpoint.port or 8001),
        "--model",
        model.checkpoint,
        "--revision",
        model.revision,
        "--tokenizer-revision",
        model.tokenizer_revision,
        "--served-model-name",
        model.served_name,
        "--quantization",
        model.quantization,
        "--dtype",
        model.compute_dtype,
        "--kv-cache-dtype",
        model.cache_dtype,
        "--max-model-len",
        str(model.context_tokens),
        "--max-num-seqs",
        str(settings.active_sequences),
        "--gpu-memory-utilization",
        str(model.gpu_memory_utilization),
        "--enable-lora",
        "--max-lora-rank",
        "32",
        "--lora-dtype",
        lora_dtype,
        "--max-loras",
        str(settings.active_sequences),
        "--no-enable-prefix-caching",
    ]
    aliases = {}
    for entry in entries:
        if entry["model_id"] != model_id or entry["status"] != "valid" or not entry.get("adapter"):
            continue
        if entry["model"] != model.model_dump():
            raise ValueError("Entry model registry differs from worker registry")
        adapter = entry["adapter"]
        name = adapter["served_name"]
        if name == model.served_name or name in aliases and aliases[name] != adapter["path"]:
            raise ValueError("Serving alias conflict; an adapter cannot resolve to base weights")
        path = Path(adapter["path"]).resolve()
        if not path.is_relative_to(Path(settings.artifact_dir).resolve()):
            raise ValueError("Only captured organizer adapter artifacts can be loaded")
        aliases[name] = str(path)
    if aliases:
        command += ["--lora-modules", *[f"{name}={path}" for name, path in sorted(aliases.items())]]
    return command


def verify_runtime(model):
    try:
        installed = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ValueError("Install the pinned vLLM runtime on the A40 inference host") from exc
    if installed != model.runtime_version:
        raise ValueError("Installed vLLM version differs from the approved registry")
