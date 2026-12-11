"""Unit tests for roast_ckpt_store SQLite WAL ledger and atomic JSON mirror."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from coffee_roast_invariant.roast_ckpt_store import (
    CheckpointNotFoundError,
    CheckpointStoreConfig,
    IdempotencyConflictError,
    RoastCkptStoreService,
    VersionConflictError,
)


class TestRoastCkptStore(unittest.TestCase):
    """Verify WAL persistence, optimistic locking, idempotency, retractions, and rollback."""

    def _commit_sample(
        self,
        store: RoastCkptStoreService,
        expected_version: int,
        batch_key: str,
        payload_hash: str,
        profile_epoch: int = 1,
    ):
        return store.commit_checkpoint(
            expected_version=expected_version,
            profile_epoch=profile_epoch,
            batch_key=batch_key,
            payload_hash=payload_hash,
            step_index=expected_version + 1,
            active_count=16,
            caramelization_index="0.412500000000",
            weights=("0.440000000000", "-0.140000000000", "0.240000000000", "0.160000000000"),
            reduction_digest=f"digest-{batch_key}",
            quarantined_drums=("DRUM-D4",),
            drum_revisions=[("DRUM-A1", "ETH-01", 8), ("DRUM-D4", "ETH-01", 8)],
        )

    def test_wal_file_persistence_and_atomic_json_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ledger.sqlite3")
            mirror_file = str(Path(tmpdir) / "mirror.json")
            store = RoastCkptStoreService(
                CheckpointStoreConfig(db_path=db_file, json_mirror_path=mirror_file)
            )
            try:
                outcome = self._commit_sample(store, 0, "lot-k1", "hash-1")
                self.assertTrue(outcome.committed)
                self.assertEqual(outcome.version, 1)
                mirror_data = json.loads(Path(mirror_file).read_text(encoding="utf-8"))
                self.assertEqual(mirror_data["active_version"], 1)
                self.assertEqual(len(mirror_data["checkpoints"]), 2)
            finally:
                store.close()

            reopened = RoastCkptStoreService(CheckpointStoreConfig(db_path=db_file))
            try:
                self.assertEqual(reopened.get_active_state(), (1, 1))
                self.assertEqual(reopened.get_checkpoint(1).batch_key, "lot-k1")
            finally:
                reopened.close()

    def test_optimistic_version_conflict_rejected(self) -> None:
        store = RoastCkptStoreService()
        try:
            self._commit_sample(store, 0, "lot-k1", "hash-1")
            with self.assertRaises(VersionConflictError):
                self._commit_sample(store, 0, "lot-k2", "hash-2")
            with self.assertRaises(VersionConflictError):
                self._commit_sample(store, 1, "lot-k3", "hash-3", profile_epoch=99)
        finally:
            store.close()

    def test_idempotent_replay_and_payload_conflict(self) -> None:
        store = RoastCkptStoreService()
        try:
            first = self._commit_sample(store, 0, "lot-dup", "hash-same")
            replay = self._commit_sample(store, 0, "lot-dup", "hash-same")
            self.assertTrue(first.committed)
            self.assertFalse(replay.committed)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version, first.version)

            with self.assertRaises(IdempotencyConflictError):
                self._commit_sample(store, 1, "lot-dup", "hash-different")
        finally:
            store.close()

    def test_rollback_advances_epoch_and_invalidates_newer_revisions(self) -> None:
        store = RoastCkptStoreService()
        try:
            self._commit_sample(store, 0, "lot-1", "h1", profile_epoch=1)
            self._commit_sample(store, 1, "lot-2", "h2", profile_epoch=1)
            rb = store.rollback_to_version(1)

            self.assertEqual(rb.rolled_back_from, 2)
            self.assertEqual(rb.restored_version, 1)
            self.assertEqual(rb.new_profile_epoch, 2)
            self.assertEqual(rb.invalidated_revisions, 2)
            self.assertEqual(store.get_active_state(), (1, 2))
            self.assertEqual(store.get_checkpoint(2).status, "ROLLED_BACK")

            after = self._commit_sample(store, 1, "lot-2-retry", "h2b", profile_epoch=2)
            self.assertEqual(after.version, 2)
            self.assertEqual(after.profile_epoch, 2)
        finally:
            store.close()

    def test_record_retraction_deactivates_drum_revisions(self) -> None:
        store = RoastCkptStoreService()
        try:
            self._commit_sample(store, 0, "lot-1", "h1", profile_epoch=1)
            rec = store.record_retraction(1, "drum-d4", "eth-01", "thermocouple_fault", 8)
            self.assertEqual(rec.drum_id, "DRUM-D4")
            self.assertEqual(rec.retracted_count, 8)
            self.assertEqual(len(store.list_retractions()), 1)
        finally:
            store.close()

    def test_missing_checkpoint_and_invalid_rollback_raise(self) -> None:
        store = RoastCkptStoreService()
        try:
            with self.assertRaises(CheckpointNotFoundError):
                store.get_checkpoint(42)
            with self.assertRaises(CheckpointNotFoundError):
                store.rollback_to_version(99)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
