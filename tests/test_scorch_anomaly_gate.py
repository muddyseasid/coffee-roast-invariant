"""Unit tests for scorch_anomaly_gate drift monitoring and drum quarantine."""

from __future__ import annotations

import unittest
from decimal import Decimal

from coffee_roast_invariant.bean_lot_reducer import LotReductionSnapshot
from coffee_roast_invariant.scorch_anomaly_gate import (
    ScorchAnomalyGateService,
    ScorchGateConfig,
)


class TestScorchAnomalyGate(unittest.TestCase):
    """Verify overflow-safe weights, drum quarantine, cross-batch drift, and fencing."""

    def _make_snapshot(
        self,
        epoch: int = 1,
        caramel_index: str = "0.250000000000",
        per_drum: dict[str, str] | None = None,
    ) -> LotReductionSnapshot:
        drum_map = per_drum if per_drum is not None else {
            "DRUM-A1": "0.200000000000",
            "DRUM-B2": "0.250000000000",
            "DRUM-C3": "0.300000000000",
        }
        return LotReductionSnapshot(
            profile_epoch=epoch,
            active_count=sum(4 for _ in drum_map),
            retracted_count=0,
            weight_total="120.000000000000",
            caramelization_index=caramel_index,
            mean_temp_z="0.1",
            mean_airflow_z="0.0",
            mean_ror_z="0.0",
            mean_crack_progress="0.1",
            grad_vector=("0.0", "0.0", "0.0", "0.0"),
            grad_sums=("0.0", "0.0", "0.0", "0.0"),
            per_drum_caramel=drum_map,
            per_drum_counts={drum: 4 for drum in drum_map},
            radix_merges=8,
            digest="gate-test",
        )

    def test_extreme_scores_avoid_overflow_and_underflow(self) -> None:
        gate = ScorchAnomalyGateService(ScorchGateConfig(), active_epoch=1)
        pos_weights = gate.safe_normalized_weights(
            {"DRUM-A1": 1200.0, "DRUM-B2": 1199.0, "DRUM-C3": -1200.0}
        )
        neg_weights = gate.safe_normalized_weights(
            {"DRUM-A1": -900.0, "DRUM-B2": -901.0, "DRUM-C3": -902.0}
        )
        self.assertLess(abs(sum(pos_weights.values(), Decimal("0")) - Decimal("1")), Decimal("1e-12"))
        self.assertLess(abs(sum(neg_weights.values(), Decimal("0")) - Decimal("1")), Decimal("1e-12"))
        self.assertGreater(pos_weights["DRUM-A1"], pos_weights["DRUM-B2"])
        self.assertEqual(pos_weights["DRUM-C3"], Decimal("0"))

    def test_anomalous_drum_quarantined_without_corrupting_median(self) -> None:
        gate = ScorchAnomalyGateService(
            ScorchGateConfig(quarantine_score_limit="1.5", extreme_temp_z_cap="4.0"),
            active_epoch=1,
        )
        snap = self._make_snapshot(
            per_drum={
                "DRUM-A1": "0.100000000000",
                "DRUM-B2": "0.150000000000",
                "DRUM-C3": "0.120000000000",
                "DRUM-D4": "3.200000000000",
            }
        )
        verdict = gate.evaluate_snapshot(snap)
        self.assertEqual(verdict.quarantined_drums, ("DRUM-D4",))
        self.assertEqual(Decimal(verdict.weight_sum_check), Decimal("1.000000000000"))

    def test_cross_batch_drift_alert_triggers_on_sudden_shift(self) -> None:
        gate = ScorchAnomalyGateService(
            ScorchGateConfig(drift_z_threshold="1.0"),
            active_epoch=1,
        )
        v1 = gate.evaluate_snapshot(self._make_snapshot(caramel_index="0.200000000000"))
        self.assertFalse(v1.drift_alert)
        v2 = gate.evaluate_snapshot(self._make_snapshot(caramel_index="2.400000000000"))
        self.assertTrue(v2.drift_alert)
        self.assertEqual(gate.baseline_index, "0.200000000000")

    def test_epoch_fencing_and_rollback_clear_quarantine(self) -> None:
        gate = ScorchAnomalyGateService(ScorchGateConfig(quarantine_score_limit="1.0"), active_epoch=1)
        bad_snap = self._make_snapshot(
            per_drum={"DRUM-A1": "0.1", "DRUM-B2": "0.1", "DRUM-D4": "3.0"}
        )
        gate.evaluate_snapshot(bad_snap)
        self.assertIn("DRUM-D4", gate.quarantined_drums)

        gate.reset_epoch(new_epoch=2, restored_baseline="0.200000000000")
        self.assertEqual(gate.active_epoch, 2)
        self.assertEqual(gate.quarantined_drums, ())
        self.assertEqual(gate.baseline_index, "0.200000000000")

        with self.assertRaises(ValueError):
            gate.evaluate_snapshot(bad_snap)

    def test_empty_drums_snapshot_handled_cleanly(self) -> None:
        gate = ScorchAnomalyGateService(active_epoch=1)
        empty_snap = self._make_snapshot(per_drum={})
        verdict = gate.evaluate_snapshot(empty_snap)
        self.assertEqual(verdict.drum_scores, ())
        self.assertEqual(verdict.weight_sum_check, "0.000000000000")

    def test_severity_overrides_with_extreme_values_and_serialization(self) -> None:
        gate = ScorchAnomalyGateService(active_epoch=1)
        snap = self._make_snapshot()
        verdict = gate.evaluate_snapshot(
            snap,
            raw_severity_overrides={"DRUM-A1": 800.0, "DRUM-B2": -800.0, "DRUM-C3": 799.0},
        )
        payload = verdict.to_dict()
        self.assertEqual(payload["profile_epoch"], 1)
        self.assertEqual(len(payload["drum_scores"]), 3)
        self.assertEqual(Decimal(payload["weight_sum_check"]), Decimal("1.000000000000"))


if __name__ == "__main__":
    unittest.main()
