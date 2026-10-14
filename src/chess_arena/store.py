"""Transactional document records with an append-only audit log.

SQLite/WAL serializes writes and a local file lock enforces one controller.
Participant work and model calls never run inside a database transaction.
"""

import fcntl
import hashlib
import json
import secrets
import time
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Column, Integer, MetaData, String, Table, Text, create_engine, event, select
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool


def uid(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(8)}"


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, url: str):
        parsed = make_url(url)
        if parsed.drivername not in ("sqlite", "sqlite+pysqlite"):
            raise ValueError("The organizer requires a local SQLite database")
        if parsed.database and parsed.database != ":memory:":
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        kwargs = {"connect_args": {"check_same_thread": False, "timeout": 30}}
        if parsed.database in (None, "", ":memory:"):
            kwargs["poolclass"] = StaticPool
        self.engine = create_engine(url, **kwargs)

        @event.listens_for(self.engine, "connect")
        def configure_sqlite(connection, _):
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")

        self.controller_lock = None
        metadata = MetaData()
        self.records = Table(
            "records",
            metadata,
            Column("kind", String, primary_key=True),
            Column("id", String, primary_key=True),
            Column("body", Text, nullable=False),
        )
        self.events = Table(
            "events",
            metadata,
            Column("seq", Integer, primary_key=True),
            Column("kind", String),
            Column("target", String),
            Column("body", Text),
        )
        metadata.create_all(self.engine)

    @contextmanager
    def transaction(self):
        with self.engine.connect() as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                yield Transaction(self, conn)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def close(self):
        self.release_controller()
        self.engine.dispose()

    def acquire_controller(self):
        if self.controller_lock is not None:
            raise RuntimeError("A controller already owns this store")
        if self.engine.url.database in (None, "", ":memory:"):
            self.controller_lock = "memory"
            return
        handle = open(str(Path(self.engine.url.database).resolve()) + ".controller.lock", "a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError("Another controller is running for this database") from exc
        self.controller_lock = handle

    def release_controller(self):
        if self.controller_lock and self.controller_lock != "memory":
            fcntl.flock(self.controller_lock, fcntl.LOCK_UN)
            self.controller_lock.close()
        self.controller_lock = None


class Transaction:
    def __init__(self, store, conn):
        self.store, self.conn = store, conn

    def get(self, kind, key, required=True):
        t = self.store.records
        row = self.conn.execute(select(t.c.body).where(t.c.kind == kind, t.c.id == key)).first()
        if row is None:
            if required:
                raise ValueError(f"Unknown {kind}: {key}")
            return None
        return json.loads(row[0])

    def all(self, kind):
        t = self.store.records
        return [
            json.loads(r[0]) for r in self.conn.execute(select(t.c.body).where(t.c.kind == kind))
        ]

    def put(self, kind, key, value):
        t = self.store.records
        body = canonical(value)
        result = self.conn.execute(
            t.update().where(t.c.kind == kind, t.c.id == key).values(body=body)
        )
        if not result.rowcount:
            self.conn.execute(t.insert().values(kind=kind, id=key, body=body))

    def append(self, kind, target, detail, actor="system"):
        self.conn.execute(
            self.store.events.insert().values(
                kind=kind,
                target=target,
                body=canonical({"at": time.time(), "actor": actor, "detail": detail}),
            )
        )

    def audit(self, target=None):
        t = self.store.events
        stmt = select(t).order_by(t.c.seq)
        if target:
            stmt = stmt.where(t.c.target == target)
        return [dict(r._mapping) | {"body": json.loads(r.body)} for r in self.conn.execute(stmt)]
