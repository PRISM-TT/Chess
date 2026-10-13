"""Fetch pinned original model configuration files for offline LoRA conversion."""

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from chess_arena.config import Settings
from chess_arena.intake import hash_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings.load(args.config)
    for name, model in settings.models.items():
        if not model.adapter_checkpoint or not re.fullmatch(r"[0-9a-f]{40}", model.adapter_revision or ""):
            raise ValueError(f"{name}: publish the original adapter checkpoint and exact revision first")
        root = args.output / name
        root.mkdir(parents=True, exist_ok=True)
        path = Path(hf_hub_download(model.adapter_checkpoint, "config.json",
                                   revision=model.adapter_revision, local_dir=root))
        identity = {"repository": model.adapter_checkpoint, "revision": model.adapter_revision,
                    "files": {"config.json": hash_file(path)}}
        previous = root / "identity.json"
        if previous.exists() and json.loads(previous.read_text()) != identity:
            raise ValueError(f"{name}: existing conversion config differs from pinned registry")
        temporary = root / "identity.partial"
        temporary.write_text(json.dumps(identity, indent=2) + "\n")
        temporary.replace(previous)
        print(f"READY {name}: original configuration only, no base weights")


if __name__ == "__main__":
    main()
