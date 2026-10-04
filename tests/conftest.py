import pytest

from chess_arena.config import Settings
from chess_arena.service import Arena
from chess_arena.store import Store


@pytest.fixture
def arena(tmp_path):
    clock = [100.0]
    settings = Settings(
        database_url=f"sqlite:///{tmp_path}/arena.db", artifact_dir=str(tmp_path / "artifacts")
    )
    instance = Arena(settings, Store(settings.database_url), monotonic=lambda: clock[0])
    instance.test_clock = clock
    yield instance
    instance.store.close()


def competition(arena, count=2):
    teams = [arena.create_team(f"Team {i}") for i in range(count)]
    entries = [arena.demo_entry(t["id"]) for t in teams]
    tree = arena.create_tournament([e["id"] for e in entries], 2026)
    match = next(m for m in tree["matches"] if m["status"] == "ready")
    claim = arena.claim(tree["id"], match["id"], "test-worker")
    arena.start(claim["game"]["id"], "test-worker")
    return teams, entries, tree, claim
