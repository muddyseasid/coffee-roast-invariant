"""Tests for gate preview isolation, optimizer noop, and ledger migration."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from coffee_roast_invariant.bean_lot_reducer import LotReductionSnapshot
from coffee_roast_invariant.maillard_step_opt import MaillardStepOptService, OptimizerConfig
from coffee_roast_invariant.roast_ckpt_store import (
    CheckpointStoreConfig,
    RoastCkptStoreService,
)
from coffee_roast_invariant.scorch_anomaly_gate import (
    ScorchAnomalyGateService,
    ScorchGateConfig,
)


def _snapshot(per_drum: dict[str, str], index: str = "0.25") -> LotReductionSnapshot:
    return LotReductionSnapshot(
        profile_epoch=1,
        active_count=len(per_drum) * 4,
        retracted_count=0,
        weight_total="120.000000000000",
        caramelization_index=index,
        mean_temp_z="0.1",
        mean_airflow_z="0.0",
        mean_ror_z="0.0",
        mean_crack_progress="0.1",
        grad_vector=("0.0", "0.0", "0.0", "0.0"),
        grad_sums=("0.0", "0.0", "0.0", "0.0"),
        per_drum_caramel=per_drum,
        per_drum_counts={d: 4 for d in per_drum},
        radix_merges=8,
        digest="preview-test",
    )


class TestPreviewDoesNotMutateGate(unittest.TestCase):
    """preview_snapshot must not move the EMA baseline or retain quarantine."""

    def test_preview_leaves_baseline_and_quarantine_untouched(self) -> None:
        gate = ScorchAnomalyGateService(
            ScorchGateConfig(quarantine_score_limit="1.0"), active_epoch=1
        )
        # Establish a baseline with a clean snapshot first.
        gate.evaluate_snapshot(_snapshot({"DRUM-A1": "0.10", "DRUM-B2": "0.11"}))
        baseline_after_seed = gate.baseline_index
        quarantined_after_seed = gate.quarantined_drums

        anomalous = _snapshot(
            {"DRUM-A1": "0.10", "DRUM-B2": "0.11", "DRUM-D4": "3.00"}
        )
        preview = gate.preview_snapshot(anomalous)
        # Preview reports the outlier but changes nothing durable.
        self.assertIn("DRUM-D4", preview.quarantined_drums)
        self.assertEqual(gate.baseline_index, baseline_after_seed)
        self.assertEqual(gate.quarantined_drums, quarantined_after_seed)

        # A subsequent real evaluation on clean data still sees the seed state.
        clean = _snapshot({"DRUM-A1": "0.10", "DRUM-B2": "0.11"})
        committed = gate.evaluate_snapshot(clean)
        self.assertEqual(gate.quarantined_drums, committed.quarantined_drums)


class TestOptimizerNoopStep(unittest.TestCase):
    """noop_step must preserve weights and step index while returning a result."""

    def test_noop_keeps_weights_and_step_fixed(self) -> None:
        opt = MaillardStepOptService(OptimizerConfig(), active_epoch=1)
        before = opt.current_weights_tuple()
        result = opt.noop_step(profile_epoch=1)
        self.assertEqual(result.weights_after, before)
        self.assertEqual(result.weights_before, before)
        self.assertEqual(result.step_index, 0)
        self.assertFalse(result.was_clipped)
        self.assertEqual(opt.step_index, 0)
        self.assertEqual(opt.current_weights_tuple(), before)

    def test_noop_rejects_stale_epoch(self) -> None:
        opt = MaillardStepOptService(active_epoch=2)
        with self.assertRaises(ValueError):
            opt.noop_step(profile_epoch=1)


class TestLedgerColumnMigration(unittest.TestCase):
    """A pre-existing ledger without the new columns opens and migrates."""

    def test_legacy_schema_gains_release_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "legacy.sqlite3")
            # Build a legacy-shaped database with the original 12-column table.
            conn = sqlite3.connect(db_file)
            conn.execute(
                "CREATE TABLE roast_checkpoints (version INTEGER PRIMARY KEY, profile_epoch INTEGER NOT NULL, "
                "batch_key TEXT NOT NULL UNIQUE, payload_hash TEXT NOT NULL, step_index INTEGER NOT NULL, "
                "active_count INTEGER NOT NULL, caramelization_index TEXT NOT NULL, weights_json TEXT NOT NULL, "
                "reduction_digest TEXT NOT NULL, quarantined_json TEXT NOT NULL, status TEXT NOT NULL, "
                "created_at_ms INTEGER NOT NULL)"
            )
            conn.execute("CREATE TABLE ledger_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL)")
            conn.execute("CREATE TABLE drum_revisions (rev_id INTEGER PRIMARY KEY AUTOINCREMENT)")
            conn.execute("CREATE TABLE retracted_roasts (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT)")
            conn.commit()
            conn.close()

            store = RoastCkptStoreService(CheckpointStoreConfig(db_path=db_file))
            try:
                cols = {
                    row[1]
                    for row in store._conn.execute(
                        "PRAGMA table_info(roast_checkpoints)"
                    ).fetchall()
                }
                for required in (
                    "model_applied",
                    "drift_alert",
                    "release_decision",
                    "release_confidence",
                    "release_rationale",
                ):
                    self.assertIn(required, cols)
                # Genesis row is present and defaults to a model-applied release.
                genesis = store.get_checkpoint(0)
                self.assertTrue(genesis.model_applied)
                self.assertEqual(genesis.release_decision, "")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
