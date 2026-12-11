"""SQLite WAL checkpoint store with optimistic locking and atomic JSON mirror."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Sequence

from coffee_roast_invariant.roast_ckpt_store.contracts import (
    CheckpointNotFoundError,
    CheckpointStoreConfig,
    CommitOutcome,
    IdempotencyConflictError,
    RetractionRecord,
    RoastCheckpointRecord,
    RollbackOutcome,
    VersionConflictError,
)

_SCHEMA_DDL: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS roast_checkpoints (version INTEGER PRIMARY KEY, profile_epoch INTEGER NOT NULL, batch_key TEXT NOT NULL UNIQUE, payload_hash TEXT NOT NULL, step_index INTEGER NOT NULL, active_count INTEGER NOT NULL, caramelization_index TEXT NOT NULL, weights_json TEXT NOT NULL, reduction_digest TEXT NOT NULL, quarantined_json TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL, model_applied INTEGER NOT NULL DEFAULT 1, drift_alert INTEGER NOT NULL DEFAULT 0, release_decision TEXT NOT NULL DEFAULT '', release_confidence TEXT NOT NULL DEFAULT '', release_rationale TEXT NOT NULL DEFAULT '')",
    "CREATE TABLE IF NOT EXISTS drum_revisions (rev_id INTEGER PRIMARY KEY AUTOINCREMENT, checkpoint_version INTEGER NOT NULL, profile_epoch INTEGER NOT NULL, drum_id TEXT NOT NULL, lot_code TEXT NOT NULL, sample_count INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1)",
    "CREATE TABLE IF NOT EXISTS retracted_roasts (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, profile_epoch INTEGER NOT NULL, drum_id TEXT NOT NULL, lot_code TEXT NOT NULL, reason TEXT NOT NULL, retracted_count INTEGER NOT NULL, created_at_ms INTEGER NOT NULL)",
)

# Columns added after the initial ledger snapshot; applied idempotently so
# pre-existing SQLite files open cleanly without losing their release state.
_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("model_applied", "INTEGER NOT NULL DEFAULT 1"),
    ("drift_alert", "INTEGER NOT NULL DEFAULT 0"),
    ("release_decision", "TEXT NOT NULL DEFAULT ''"),
    ("release_confidence", "TEXT NOT NULL DEFAULT ''"),
    ("release_rationale", "TEXT NOT NULL DEFAULT ''"),
)

_GENESIS_WEIGHTS = '["0.450000000000","-0.150000000000","0.250000000000","0.150000000000"]'


class RoastCkptStoreService:
    """Manages ACID roast checkpoints, drum revisions, retractions, and rollbacks."""

    def __init__(self, config: CheckpointStoreConfig | None = None) -> None:
        self._config = config or CheckpointStoreConfig()
        self._lock = threading.RLock()
        if self._config.db_path != ":memory:":
            Path(self._config.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._config.db_path, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Configure WAL pragmas and initialize ledger tables inside BEGIN IMMEDIATE."""
        with self._lock:
            cur = self._conn.cursor()
            if self._config.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute(f"PRAGMA busy_timeout={int(self._config.busy_timeout_ms)}")
            cur.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _SCHEMA_DDL:
                    cur.execute(stmt)
                existing_columns = {
                    row["name"]
                    for row in cur.execute("PRAGMA table_info(roast_checkpoints)").fetchall()
                }
                for column_name, column_ddl in _COLUMN_MIGRATIONS:
                    if column_name not in existing_columns:
                        cur.execute(
                            f"ALTER TABLE roast_checkpoints ADD COLUMN {column_name} {column_ddl}"
                        )
                cur.execute("INSERT OR IGNORE INTO ledger_meta VALUES ('active_version', '0')")
                cur.execute("INSERT OR IGNORE INTO ledger_meta VALUES ('active_epoch', '1')")
                cur.execute(
                    "INSERT OR IGNORE INTO roast_checkpoints "
                    "(version, profile_epoch, batch_key, payload_hash, step_index, active_count, "
                    "caramelization_index, weights_json, reduction_digest, quarantined_json, status, "
                    "created_at_ms, model_applied, drift_alert, release_decision, release_confidence, "
                    "release_rationale) VALUES "
                    "(0, 1, '__genesis__', 'genesis', 0, 0, '0.000000000000', ?, 'genesis', '[]', 'ACTIVE', 0, 1, 0, '', '', '')",
                    (_GENESIS_WEIGHTS,),
                )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RoastCheckpointRecord:
        w = json.loads(row["weights_json"])
        q = json.loads(row["quarantined_json"])
        keys = row.keys()
        return RoastCheckpointRecord(
            int(row["version"]), int(row["profile_epoch"]), str(row["batch_key"]), str(row["payload_hash"]),
            int(row["step_index"]), int(row["active_count"]), str(row["caramelization_index"]),
            (str(w[0]), str(w[1]), str(w[2]), str(w[3])), str(row["reduction_digest"]),
            tuple(str(item) for item in q), str(row["status"]), int(row["created_at_ms"]),
            model_applied=bool(row["model_applied"]) if "model_applied" in keys else True,
            drift_alert=bool(row["drift_alert"]) if "drift_alert" in keys else False,
            release_decision=str(row["release_decision"]) if "release_decision" in keys else "",
            release_confidence=str(row["release_confidence"]) if "release_confidence" in keys else "",
            release_rationale=str(row["release_rationale"]) if "release_rationale" in keys else "",
        )

    def _read_meta(self, cur: sqlite3.Cursor) -> tuple[int, int]:
        rows = cur.execute("SELECT meta_key, meta_value FROM ledger_meta").fetchall()
        meta = {row["meta_key"]: int(row["meta_value"]) for row in rows}
        return meta.get("active_version", 0), meta.get("active_epoch", 1)

    def _write_json_mirror(self) -> None:
        if not self._config.json_mirror_path:
            return
        mirror = Path(self._config.json_mirror_path)
        mirror.parent.mkdir(parents=True, exist_ok=True)
        ver, epoch = self.get_active_state()
        payload = {"active_version": ver, "active_epoch": epoch, "checkpoints": [c.to_dict() for c in self.list_checkpoints()]}
        tmp = mirror.with_name(f".{mirror.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, mirror)

    def get_active_state(self) -> tuple[int, int]:
        with self._lock:
            return self._read_meta(self._conn.cursor())

    def get_checkpoint(self, version: int) -> RoastCheckpointRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM roast_checkpoints WHERE version = ?", (int(version),)).fetchone()
            if row is None:
                raise CheckpointNotFoundError(f"Checkpoint version {version} not found")
            return self._row_to_record(row)

    def list_checkpoints(self) -> tuple[RoastCheckpointRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM roast_checkpoints ORDER BY version ASC").fetchall()
            return tuple(self._row_to_record(row) for row in rows)

    def list_retractions(self) -> tuple[RetractionRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM retracted_roasts ORDER BY retraction_id ASC").fetchall()
            return tuple(
                RetractionRecord(
                    int(r["retraction_id"]), int(r["profile_epoch"]), str(r["drum_id"]),
                    str(r["lot_code"]), str(r["reason"]), int(r["retracted_count"]), int(r["created_at_ms"]),
                )
                for r in rows
            )

    def commit_checkpoint(
        self,
        expected_version: int,
        profile_epoch: int,
        batch_key: str,
        payload_hash: str,
        step_index: int,
        active_count: int,
        caramelization_index: str,
        weights: tuple[str, str, str, str],
        reduction_digest: str,
        quarantined_drums: Sequence[str] = (),
        drum_revisions: Sequence[tuple[str, str, int]] = (),
        model_applied: bool = True,
        drift_alert: bool = False,
        release_decision: str = "",
        release_confidence: str = "",
        release_rationale: str = "",
    ) -> CommitOutcome:
        """Atomically commit a checkpoint with optimistic locking and idempotency."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        now_ms = int(time.time() * 1000)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                existing = cur.execute(
                    "SELECT * FROM roast_checkpoints WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) == payload_hash:
                        rec = self._row_to_record(existing)
                        cur.execute("COMMIT")
                        return CommitOutcome(False, True, rec.version, rec.profile_epoch, rec)
                    cur.execute("ROLLBACK")
                    raise IdempotencyConflictError(f"batch_key '{batch_key}' payload mismatch")

                active_ver, active_epoch = self._read_meta(cur)
                if active_ver != int(expected_version):
                    cur.execute("ROLLBACK")
                    raise VersionConflictError(f"Expected version {expected_version}, active {active_ver}")
                if int(profile_epoch) != active_epoch:
                    cur.execute("ROLLBACK")
                    raise VersionConflictError(f"Expected epoch {active_epoch}, got {profile_epoch}")

                next_ver = active_ver + 1
                cur.execute(
                    "DELETE FROM roast_checkpoints WHERE version >= ? AND status = 'ROLLED_BACK'",
                    (next_ver,),
                )
                cur.execute(
                    "INSERT INTO roast_checkpoints "
                    "(version, profile_epoch, batch_key, payload_hash, step_index, active_count, "
                    "caramelization_index, weights_json, reduction_digest, quarantined_json, status, "
                    "created_at_ms, model_applied, drift_alert, release_decision, release_confidence, "
                    "release_rationale) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?, ?)",
                    (
                        next_ver, active_epoch, batch_key, payload_hash, int(step_index),
                        int(active_count), str(caramelization_index), json.dumps(list(weights)),
                        str(reduction_digest), json.dumps(sorted(set(quarantined_drums))), now_ms,
                        1 if model_applied else 0, 1 if drift_alert else 0,
                        str(release_decision), str(release_confidence), str(release_rationale),
                    ),
                )
                for drum_id, lot_code, sample_count in drum_revisions:
                    cur.execute(
                        "INSERT INTO drum_revisions (checkpoint_version, profile_epoch, drum_id, lot_code, sample_count, active) "
                        "VALUES (?, ?, ?, ?, ?, 1)",
                        (next_ver, active_epoch, drum_id, lot_code, int(sample_count)),
                    )
                cur.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'active_version'", (str(next_ver),))
                row = cur.execute("SELECT * FROM roast_checkpoints WHERE version = ?", (next_ver,)).fetchone()
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise

            record = self._row_to_record(row)
            self._write_json_mirror()
            return CommitOutcome(True, False, next_ver, active_epoch, record)

    def record_retraction(
        self, profile_epoch: int, drum_id: str, lot_code: str, reason: str, retracted_count: int
    ) -> RetractionRecord:
        """Persist a late-drum retraction and deactivate matching drum revisions."""
        now_ms = int(time.time() * 1000)
        clean_drum, clean_lot = drum_id.strip().upper(), lot_code.strip().upper()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    "INSERT INTO retracted_roasts (profile_epoch, drum_id, lot_code, reason, retracted_count, created_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (int(profile_epoch), clean_drum, clean_lot, reason, int(retracted_count), now_ms),
                )
                ret_id = int(cur.lastrowid)
                cur.execute(
                    "UPDATE drum_revisions SET active = 0 WHERE profile_epoch = ? AND drum_id = ? AND (? = '' OR lot_code = ?)",
                    (int(profile_epoch), clean_drum, clean_lot, clean_lot),
                )
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise
            self._write_json_mirror()
            return RetractionRecord(ret_id, int(profile_epoch), clean_drum, clean_lot, reason, int(retracted_count), now_ms)

    def rollback_to_version(self, target_version: int) -> RollbackOutcome:
        """Roll back ledger to target_version and monotonically advance profile_epoch."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                active_ver, active_epoch = self._read_meta(cur)
                target_row = cur.execute(
                    "SELECT * FROM roast_checkpoints WHERE version = ?", (int(target_version),)
                ).fetchone()
                if target_row is None:
                    cur.execute("ROLLBACK")
                    raise CheckpointNotFoundError(f"Unknown checkpoint version {target_version}")
                if int(target_version) > active_ver:
                    cur.execute("ROLLBACK")
                    raise VersionConflictError(f"Target version {target_version} > active {active_ver}")

                cur.execute("UPDATE roast_checkpoints SET status = 'ROLLED_BACK' WHERE version > ?", (int(target_version),))
                invalidated = int(
                    cur.execute("UPDATE drum_revisions SET active = 0 WHERE checkpoint_version > ?", (int(target_version),)).rowcount
                )
                new_epoch = active_epoch + 1
                cur.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'active_version'", (str(int(target_version)),))
                cur.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'active_epoch'", (str(new_epoch),))
                cur.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    cur.execute("ROLLBACK")
                raise

            restored = self._row_to_record(target_row)
            self._write_json_mirror()
            return RollbackOutcome(active_ver, int(target_version), new_epoch, restored, invalidated)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
