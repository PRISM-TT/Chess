import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from chess_arena.store import Store


def test_wal_backup_preserves_committed_records_and_audit(tmp_path):
    path = tmp_path / "arena.db"
    store = Store(f"sqlite:///{path}")
    with store.transaction() as tx:
        tx.put("result", "game", {"winner": "white"})
        tx.append("result_accepted", "game", {"winner": "white"})
    with pytest.raises(RuntimeError), store.transaction() as tx:
        tx.put("result", "game", {"winner": "black"})
        tx.append("result_accepted", "game", {"winner": "black"})
        raise RuntimeError("interrupted acceptance")
    with store.engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
        assert connection.exec_driver_sql("PRAGMA synchronous").scalar() == 2
    assert Path(str(path) + "-wal").stat().st_size > 0
    backup = tmp_path / "backup.db"
    with sqlite3.connect(path) as source, sqlite3.connect(backup) as destination:
        source.backup(destination)
    restored = Store(f"sqlite:///{backup}")
    try:
        with restored.transaction() as tx:
            assert tx.get("result", "game") == {"winner": "white"}
            assert len(tx.audit("game")) == 1
    finally:
        restored.close()
        store.close()


def test_controller_crash_releases_lock_and_rolls_back_partial_write(tmp_path):
    path = tmp_path / "crash.db"
    script = """
import os
import sys
from chess_arena.store import Store
store = Store(sys.argv[1])
store.acquire_controller()
with store.transaction() as tx:
    tx.put('result', 'committed', {'winner': 'white'})
with store.transaction() as tx:
    tx.put('result', 'partial', {'winner': 'black'})
    os._exit(0)
"""
    environment = os.environ | {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    subprocess.run([sys.executable, "-c", script, f"sqlite:///{path}"],
                   env=environment, check=True, timeout=15)
    store = Store(f"sqlite:///{path}")
    try:
        store.acquire_controller()
        with store.transaction() as tx:
            assert tx.get("result", "committed") == {"winner": "white"}
            assert tx.get("result", "partial", required=False) is None
        with store.engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA integrity_check").scalar() == "ok"
    finally:
        store.close()
