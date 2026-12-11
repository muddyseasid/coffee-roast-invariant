"""Unit tests for release_decision sample-size-aware adjudication."""

from __future__ import annotations

import unittest
from decimal import Decimal

from coffee_roast_invariant.release_decision import (
    ReleaseDecisionConfig,
    ReleaseDecisionService,
)
from coffee_roast_invariant.scorch_anomaly_gate.contracts import (
    DrumRiskScore,
    ScorchGateVerdict,
)


def _verdict(
    drums: tuple[tuple[str, int, bool, str, str], ...],
    drift_alert: bool = False,
) -> ScorchGateVerdict:
    scores = tuple(
        DrumRiskScore(
            drum_id=drum_id,
            sample_count=count,
            caramel_score="0.100000000000",
            deviation_from_median="0.100000000000",
            normalized_risk_weight=weight,
            quarantined=quarantined,
            reason=reason,
        )
        for drum_id, count, quarantined, reason, weight in drums
    )
    quarantined = tuple(sorted(d[0] for d in drums if d[2]))
    return ScorchGateVerdict(
        profile_epoch=1,
        batch_caramel_index="0.100000000000",
        baseline_caramel_index="0.100000000000",
        drift_delta="0.000000000000",
        drift_alert=drift_alert,
        quarantined_drums=quarantined,
        drum_scores=scores,
        weight_sum_check="1.000000000000",
    )


class TestReleaseDecisionService(unittest.TestCase):
    """Verify HOLD/RELEASE adjudication, confidence tiers, and written basis."""

    def setUp(self) -> None:
        self.service = ReleaseDecisionService(ReleaseDecisionConfig())

    def test_clean_well_sampled_lot_is_released(self) -> None:
        verdict = _verdict(
            tuple((f"DRUM-{i}", 8, False, "nominal", "0.250000000000") for i in range(4))
        )
        decision = self.service.adjudicate(verdict, total_samples=32)
        self.assertEqual(decision.decision, "RELEASE")
        self.assertEqual(decision.confidence, "high")
        self.assertIn("CLEAN_ENOUGH_EVIDENCE", decision.rationale_codes)
        self.assertTrue(decision.rationale.startswith("RELEASE"))

    def test_tiny_clean_lot_is_held_for_insufficient_samples(self) -> None:
        verdict = _verdict(
            (("DRUM-A1", 1, False, "nominal", "0.500000000000"),
             ("DRUM-B2", 2, False, "nominal", "0.500000000000"))
        )
        decision = self.service.adjudicate(verdict, total_samples=3)
        self.assertEqual(decision.decision, "HOLD")
        self.assertEqual(decision.confidence, "low")
        self.assertIn("INSUFFICIENT_SAMPLES", decision.rationale_codes)
        self.assertIn("under-powered", decision.rationale)

    def test_quarantined_drum_forces_hold_even_with_ample_samples(self) -> None:
        verdict = _verdict(
            (
                ("DRUM-A1", 10, False, "nominal", "0.400000000000"),
                ("DRUM-B2", 10, False, "nominal", "0.400000000000"),
                ("DRUM-D4", 10, True, "cross_drum_scorch_outlier", "0.200000000000"),
            )
        )
        decision = self.service.adjudicate(verdict, total_samples=30)
        self.assertEqual(decision.decision, "HOLD")
        self.assertIn("QUARANTINED_DRUM_PRESENT", decision.rationale_codes)
        self.assertIn("DRUM-D4", decision.rationale)
        self.assertEqual(decision.quarantined_drums, ("DRUM-D4",))
        self.assertEqual(decision.quarantined_sample_count, 10)

    def test_medium_confidence_band_between_thresholds(self) -> None:
        config = ReleaseDecisionConfig(min_release_samples=8, confident_sample_size=24)
        service = ReleaseDecisionService(config)
        verdict = _verdict((("DRUM-A1", 12, False, "nominal", "1.000000000000"),))
        decision = service.adjudicate(verdict, total_samples=12)
        self.assertEqual(decision.decision, "RELEASE")
        self.assertEqual(decision.confidence, "medium")

    def test_risk_share_breach_holds_lot(self) -> None:
        config = ReleaseDecisionConfig(max_hold_risk_fraction="0.20")
        service = ReleaseDecisionService(config)
        verdict = _verdict(
            (
                ("DRUM-A1", 10, False, "nominal", "0.300000000000"),
                ("DRUM-D4", 10, True, "cross_drum_scorch_outlier", "0.700000000000"),
            )
        )
        decision = service.adjudicate(verdict, total_samples=20)
        self.assertEqual(decision.decision, "HOLD")
        # One of two drums quarantined => risk fraction 0.5 > 0.20.
        self.assertGreater(Decimal(decision.quarantined_risk_fraction), Decimal("0.20"))
        self.assertTrue(
            "QUARANTINED_DRUM_PRESENT" in decision.rationale_codes
            or "QUARANTINED_RISK_SHARE_HIGH" in decision.rationale_codes
        )

    def test_serialization_includes_written_rationale(self) -> None:
        verdict = _verdict((("DRUM-A1", 30, False, "nominal", "1.000000000000"),))
        payload = self.service.adjudicate(verdict, total_samples=30).to_dict()
        self.assertEqual(payload["decision"], "RELEASE")
        self.assertIn("rationale", payload)
        self.assertIn("evidence", payload)
        self.assertEqual(payload["evidence"][0]["drum_id"], "DRUM-A1")


if __name__ == "__main__":
    unittest.main()
