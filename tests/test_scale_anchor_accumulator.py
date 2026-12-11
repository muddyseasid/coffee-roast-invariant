"""Unit tests for cross-micro-batch scale anchor accumulation."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from coffee_roast_invariant.caramel_curve_scale import (
    CaramelCurveScaleService,
    ScaleAnchorAccumulator,
    ScaleConfig,
)
from coffee_roast_invariant.roaster_drum_intake import (
    IntakePolicy,
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)


class TestScaleAnchorAccumulator(unittest.TestCase):
    """Verify accumulator anchors match full-batch anchors under any split."""

    def setUp(self) -> None:
        self.intake = RoasterDrumIntakeService(IntakePolicy(enforce_temp_bounds=False))
        self.cfg = ScaleConfig()

    def _stream(self, offset: float, count: int = 36) -> list[RoastTelemetryPoint]:
        rng = random.Random(11)
        return [
            RoastTelemetryPoint(
                drum_id=f"DRUM-{i % 4}",
                lot_code=f"LOT-{i % 2}",
                tick_ms=1000 + i * 500,
                bean_temp_c=185.0 + 22.0 * (i / count) + rng.uniform(-2, 2) + offset,
                exhaust_airflow_cfm=520.0 + rng.uniform(-8, 8),
                rate_of_rise_cpm=10.0 - 4.0 * (i / count) + rng.uniform(-0.3, 0.3),
                first_crack_offset_s=float(max(0, i - 14) * 5),
                batch_weight_kg=13.0 + (i % 3) * 2,
            )
            for i in range(count)
        ]

    def _accepted(self, points: list[RoastTelemetryPoint]):
        return self.intake.ingest_points(points, profile_epoch=1).accepted

    def test_accumulator_matches_full_batch_for_every_chunk(self) -> None:
        samples = self._accepted(self._stream(offset=0.0))
        full_anchor = CaramelCurveScaleService(self.cfg, active_epoch=1).fit_anchor(
            samples, profile_epoch=1
        )
        for chunk in (1, 3, 5, 11, len(samples)):
            acc = ScaleAnchorAccumulator(self.cfg, profile_epoch=1)
            for offset in range(0, len(samples), chunk):
                acc.fold(samples[offset : offset + chunk])
            self.assertEqual(acc.build_anchor(), full_anchor, msg=f"chunk={chunk}")

    def test_baseline_offset_keeps_accumulated_anchor_invariant(self) -> None:
        base = self._accepted(self._stream(offset=0.0))
        shifted = self._accepted(self._stream(offset=1e9))
        base_anchor = ScaleAnchorAccumulator(self.cfg, 1)
        shift_anchor = ScaleAnchorAccumulator(self.cfg, 1)
        for offset in range(0, len(base), 7):
            base_anchor.fold(base[offset : offset + 7])
            shift_anchor.fold(shifted[offset : offset + 7])
        a_base, a_shift = base_anchor.build_anchor(), shift_anchor.build_anchor()
        self.assertLess(
            abs(Decimal(a_base.temp_std) - Decimal(a_shift.temp_std)), Decimal("1e-7")
        )
        self.assertEqual(a_base.zero_variance_features, a_shift.zero_variance_features)
        self.assertEqual(a_base.sample_count, a_shift.sample_count)

    def test_accumulate_and_transform_reconciles_features_at_final_anchor(self) -> None:
        samples = self._accepted(self._stream(offset=0.0))
        full = CaramelCurveScaleService(self.cfg, active_epoch=1)
        _, full_feats = full.fit_and_transform(samples, profile_epoch=1)

        split = CaramelCurveScaleService(self.cfg, active_epoch=1)
        for offset in range(0, len(samples), 6):
            split.accumulator.fold(samples[offset : offset + 6])
        final_anchor = split.accumulator.build_anchor()
        split_feats = split.transform_samples(samples, final_anchor)
        self.assertEqual(tuple(full_feats), tuple(split_feats))

    def test_reset_clears_accumulator_and_fences_epoch(self) -> None:
        samples = self._accepted(self._stream(offset=0.0, count=8))
        acc = ScaleAnchorAccumulator(self.cfg, profile_epoch=1)
        acc.fold(samples)
        self.assertEqual(acc.sample_count, 8)
        acc.reset(2)
        self.assertEqual(acc.profile_epoch, 2)
        self.assertEqual(acc.sample_count, 0)
        self.assertTrue(acc.build_anchor().is_empty)


if __name__ == "__main__":
    unittest.main()
