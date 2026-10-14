"""Versioned development settings and explicit official-release gates."""

import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Clock(Strict):
    white: float = Field(gt=0)
    black: float = Field(gt=0)
    increment: float = Field(default=0, ge=0)


class LlamaAdapter(Strict):
    """Organizer registration of a validated source and its converted GGUF."""

    slot: int = Field(ge=0)
    source_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Model(Strict):
    checkpoint: str
    revision: str
    tokenizer_revision: str
    served_name: str
    backend: Literal["mock", "ollama", "llamacpp", "vllm"] = "mock"
    url: str = "http://127.0.0.1:11434"
    quantization: str = "development-mock"
    weight_bits: int = 4
    compute_dtype: str = "unverified"
    cache_dtype: str = "unverified"
    context_tokens: int = Field(default=4096, gt=0)
    adapter_shapes: dict[str, list[int]] = Field(default_factory=dict)
    compatibility_verified: bool = False
    resident_verified: bool = False
    gpu_memory_utilization: float | None = Field(default=None, gt=0, lt=1)
    runtime_version: str | None = None
    max_sequences: int | None = Field(default=None, ge=1)
    llama_adapters: dict[str, LlamaAdapter] = Field(default_factory=dict)
    adapter_checkpoint: str | None = None
    adapter_revision: str | None = None

    @field_validator("llama_adapters")
    @classmethod
    def validate_llama_adapters(cls, value):
        slots = sorted(adapter.slot for adapter in value.values())
        if slots != list(range(len(slots))):
            raise ValueError("llama.cpp adapter slots must be distinct and contiguous from zero")
        return value


class RemoteInference(Strict):
    manager_url: str = "http://127.0.0.1:18080"
    token_env: str = "CHESS_RUNPOD_TOKEN"
    profile_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    startup_seconds: float = Field(default=600, gt=0)
    control_seconds: float = Field(default=10, gt=0)
    lease_seconds: float = Field(default=30, gt=2)

    @field_validator("manager_url")
    @classmethod
    def loopback_only(cls, value):
        url = urlparse(value)
        if (url.scheme != "http" or url.hostname != "127.0.0.1" or url.username
                or url.password or url.query or url.fragment or url.path not in ("", "/")):
            raise ValueError("Use an HTTP loopback endpoint through the SSH tunnel")
        return value.rstrip("/")


class Settings(Strict):
    mode: Literal["development", "official"] = "development"
    ruleset: str = "triad-chess-dev-v1"
    database_url: str = "sqlite:///data/arena.db"
    artifact_dir: str = "data/artifacts"
    main_clock: Clock = Field(default_factory=lambda: Clock(white=600, black=600, increment=0))
    armageddon_clock: Clock = Field(
        default_factory=lambda: Clock(white=300, black=180, increment=0)
    )
    invalid_limit: int = Field(default=3, ge=1)
    max_plies: int | None = Field(default=None, ge=1)
    active_matches: int = Field(default=2, ge=1)
    active_sequences: int = Field(default=4, ge=1)
    # Legacy registry fields, retained for loading older development configs.
    # Generation is bounded by participant controls, clocks and model context.
    prompt_tokens: int | None = Field(default=None, ge=1)
    output_tokens: int | None = Field(default=None, ge=1)
    message_bytes: int = Field(default=65536, ge=1024)
    startup_seconds: float = Field(default=15, gt=0)
    shutdown_seconds: float = Field(default=3, gt=0)
    lease_seconds: float = Field(default=30, gt=2)
    cpu_limit: float = Field(default=1, gt=0)
    memory_mb: int = Field(default=512, ge=64)
    pids_limit: int = Field(default=64, ge=8)
    workspace_mb: int = Field(default=64, ge=1)
    log_bytes: int = Field(default=65536, ge=1024)
    adapter_max_bytes: int | None = Field(default=None, gt=0)
    source_max_bytes: int = Field(default=256 * 1024 * 1024, gt=0)
    adapter_dtype: Literal["F16", "BF16", "F32"] | None = None
    models: dict[str, Model] = Field(
        min_length=1,
        default_factory=lambda: {
            "dev-mock": Model(
                checkpoint="mock",
                revision="mock-v1",
                tokenizer_revision="mock-v1",
                served_name="mock",
            )
        },
    )
    release_parameters_approved: bool = False
    rehearsal: dict[str, bool] = Field(default_factory=dict)
    recovery_policy: Literal["operator-hold", "replay-game"] = "operator-hold"
    cutoff_utc: str | None = None
    remote_inference: RemoteInference | None = None
    docker_gateway_bridge_image: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")

    @field_validator("database_url")
    @classmethod
    def validate_database(cls, value):
        try:
            parsed = make_url(value)
        except ArgumentError as exc:
            raise ValueError("Use a local SQLite database URL") from exc
        if parsed.drivername not in ("sqlite", "sqlite+pysqlite"):
            raise ValueError("Use a local SQLite database URL")
        return value

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def snapshot(self):
        # Store competition policy without database credentials or host artifact paths.
        return self.model_dump(exclude={"database_url", "artifact_dir"})

    @field_validator("cutoff_utc")
    @classmethod
    def validate_cutoff(cls, value):
        if value:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("Submission cutoff must include a timezone")
        return value

    def release_errors(self) -> list[str]:
        errors = []
        if not self.release_parameters_approved:
            errors.append("Event parameter schedule has not been approved")
        if not self.adapter_max_bytes or not self.adapter_dtype:
            errors.append("Adapter byte cap and dtype are required")
        if not self.cutoff_utc:
            errors.append("Submission cutoff is required")
        if self.recovery_policy == "operator-hold":
            errors.append("Publish the recovery policy")
        if make_url(self.database_url).database in (None, "", ":memory:"):
            errors.append("Official deployment requires a persistent SQLite database on local disk")
        if not self.remote_inference:
            errors.append("Official chess requires dedicated RunPod inference through the local gateway")
        for key, model in self.models.items():
            if self.remote_inference:
                if model.backend != "llamacpp" or model.quantization != "Q4_K_M" or model.weight_bits != 4:
                    errors.append(f"{key}: requires the rehearsed dedicated GGUF backend")
                if not re.fullmatch(r"[0-9a-f]{64}", model.revision):
                    errors.append(f"{key}: pin the base GGUF SHA-256")
                if not re.fullmatch(r"[0-9a-f]{40}(?:\+k2-end-tags-v1)?", model.runtime_version or ""):
                    errors.append(f"{key}: pin llama.cpp runtime and compatibility patch")
                if not re.fullmatch(r"[0-9a-f]{40}", model.adapter_revision or ""):
                    errors.append(f"{key}: pin the original adapter checkpoint revision")
            elif model.backend != "vllm" or model.weight_bits != 4:
                errors.append(f"{key}: requires a rehearsed INT4 shared-LoRA backend")
            if not model.compatibility_verified or not model.resident_verified:
                errors.append(f"{key}: model/adapter compatibility and residency are unverified")
            if not model.runtime_version or not self.remote_inference and not model.gpu_memory_utilization:
                errors.append(f"{key}: pin runtime version and measured GPU memory reservation")
            if not model.adapter_shapes or "unverified" in (model.compute_dtype, model.cache_dtype):
                errors.append(f"{key}: tensor schema and compute/cache dtypes are required")
            if not self.remote_inference and (not re.fullmatch(r"[0-9a-f]{40}", model.revision) or not re.fullmatch(
                r"[0-9a-f]{40}", model.tokenizer_revision
            )):
                errors.append(f"{key}: pin checkpoint and tokenizer commit revisions")
        if self.remote_inference:
            if not self.remote_inference.profile_digest:
                errors.append("Pin the rehearsed RunPod GPU profile digest")
            if self.active_matches < 2 or self.active_sequences < 2 * self.active_matches:
                errors.append("Dedicated inference requires at least two matches and two sequences per match")
        elif sum(m.gpu_memory_utilization or 0 for m in self.models.values()) > 0.9:
            errors.append(
                "Resident model reservations exceed the 90% A40 budget; preserve headroom"
            )
        capacity_checks = ("dedicated_capacity", "four_largest_workers", "adapter_conversion",
                           "remote_lifecycle", "remote_cancellation", "remote_recovery") if self.remote_inference else (
            "a40_capacity", "rank32", "two_bases", "shared_base")
        for check in (*capacity_checks,
            "pondering",
            "cancellation",
            "suspension",
            "container_isolation",
            "build_isolation",
            "full_bracket",
            "recovery",
            "backup_restore",
            "tool_provenance",
            "privacy_policy",
        ):
            if not self.rehearsal.get(check):
                errors.append(f"Rehearsal missing: {check}")
        return errors

    @classmethod
    def load(cls, path: str | None = None) -> "Settings":
        values = json.loads(Path(path).read_text()) if path else {}
        if os.environ.get("CHESS_DATABASE_URL"):
            values["database_url"] = os.environ["CHESS_DATABASE_URL"]
        if sys.platform == "darwin" and os.environ.get("CHESS_DOCKER_GATEWAY_BRIDGE_IMAGE"):
            values["docker_gateway_bridge_image"] = os.environ["CHESS_DOCKER_GATEWAY_BRIDGE_IMAGE"]
        return cls.model_validate(values)
