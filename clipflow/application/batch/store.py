"""Small SQLite checkpoints; connections are never shared across threads or native work."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from clipflow.catalog.payloads import encode_json, payload_identity

STAGES = ("index", "describe", "plan", "render", "audit", "finish")


class BatchStore:
    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def create(cls, path, config):
        path = Path(path)
        if path.exists():
            raise FileExistsError("Batch journal already exists")
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                PRAGMA user_version=1;
                CREATE TABLE job (id INTEGER PRIMARY KEY CHECK(id=1), config TEXT NOT NULL,
                    config_hash TEXT NOT NULL, state TEXT NOT NULL, cancel INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '', error TEXT, audio_sha256 TEXT,
                    max_requests INTEGER NOT NULL, revision INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE stages (name TEXT PRIMARY KEY, position INTEGER UNIQUE, status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0, result TEXT, artifacts TEXT, error TEXT);
                CREATE TABLE requests (request_id TEXT UNIQUE NOT NULL, key TEXT PRIMARY KEY,
                    stage TEXT NOT NULL, payload TEXT NOT NULL, response TEXT, response_hash TEXT, status TEXT NOT NULL,
                    error TEXT);
            """)
            db.execute(
                "INSERT INTO job(id,config,config_hash,state,max_requests) VALUES(1,?,?,?,?)",
                (encode_json(config), payload_identity(config), "pending", config["max_model_requests"]),
            )
            db.executemany(
                "INSERT INTO stages(name,position,status) VALUES(?,?,?)",
                [(name, i, "pending") for i, name in enumerate(STAGES)],
            )
        return cls(path)

    @contextmanager
    def db(self, *, write=False):
        connection = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            if connection.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise ValueError("Unsupported batch journal version")
            if write:
                connection.execute("BEGIN IMMEDIATE")
            with connection:
                yield connection
        finally:
            connection.close()

    def snapshot(self):
        with self.db() as db:
            job = dict(db.execute("SELECT * FROM job WHERE id=1").fetchone())
            job["config"] = json.loads(job["config"])
            if payload_identity(job["config"]) != job["config_hash"]:
                raise ValueError("Batch configuration integrity check failed")
            stages = [dict(row) for row in db.execute("SELECT * FROM stages ORDER BY position")]
            if [s["name"] for s in stages] != list(STAGES):
                raise ValueError("Batch stage journal is incomplete")
            incomplete = False
            for stage in stages:
                if stage["status"] == "done":
                    if incomplete or stage["attempts"] < 1:
                        raise ValueError("Batch checkpoint stages are out of order")
                else:
                    incomplete = True
                stage["result"] = json.loads(stage["result"]) if stage["result"] else None
                stage["artifacts"] = json.loads(stage["artifacts"]) if stage["artifacts"] else {}
            if job["state"] == "completed" and incomplete:
                raise ValueError("Completed batch has incomplete checkpoint stages")
            job["stages"] = stages
            job["model_requests"] = db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
            pending = db.execute("SELECT request_id FROM requests WHERE status='pending'").fetchall()
            if len(pending) > 1:
                raise ValueError("Batch journal has multiple pending requests")
            job["pending_request_id"] = pending[0][0] if pending else None
            return job

    def update(self, **values):
        allowed = {"state", "message", "error", "audio_sha256", "cancel", "max_requests"}
        if not values or not set(values) <= allowed:
            raise ValueError("Invalid batch state update")
        with self.db(write=True) as db:
            db.execute(
                "UPDATE job SET " + ",".join(f"{k}=?" for k in values) + ",revision=revision+1 WHERE id=1",
                tuple(values.values()),
            )
