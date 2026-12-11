"""Unit tests for caramel_curve_scale midpoint-anchored normalization."""

from __future__ import annotations

import unittest
from decimal import Decimal

from coffee_roast_invariant.caramel_curve_scale import (
    CaramelCurveScaleService,
    ScaleConfig,
)
from coffee_roast_invariant.roaster_drum_intake import (
    IntakePolicy,
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)


class TestCaramelCurveScale(unittest.TestCase):
    """Verify shift invariance, zero-variance/empty guards, saturation, and epoch fencing."""

    def setUp(self) -> None:
        self.intake = RoasterDrumIntakeService(IntakePolicy(enforce_temp_bounds=False))
        self.scaler = CaramelCurveScaleService(ScaleConfig(), active_epoch=1)

    def _build_samples(self, temp_offset: float = 0.0, constant: bool = False):
        temps = [200.0, 200.0, 200.0, 200.0] if constant else [190.0, 198.0, 206.0, 214.0]
        airflows = [500.0, 500.0, 500.0, 500.0] if constant else [480.0, 510.0, 540.0, 570.0]
        rors = [8.0, 8.0, 8.0, 8.0] if constant else [12.0, 10.0, 8.0, 6.0]
        points = [
            RoastTelemetryPoint(
                drum_id=f"DRUM-{idx}",
                lot_code="ETH-01",
                tick_ms=1000 + idx * 500,
                bean_temp_c=temps[idx] + temp_offset,
                exhaust_airflow_cfm=airflows[idx],
                rate_of_rise_cpm=rors[idx],
                first_crack_offset_s=float(idx * 15),
                batch_weight_kg=15.0,
            )
            for idx in range(4)
        ]
        return self.intake.ingest_points(points, profile_epoch=1).accepted

    def test_large_baseline_shift_invariance(self) -> None:
        base_samples = self._build_samples(temp_offset=0.0)
        shifted_samples = self._build_samples(temp_offset=1e9)

        anchor_base, feats_base = self.scaler.fit_and_transform(base_samples, profile_epoch=1)
        scaler_shifted = CaramelCurveScaleService(ScaleConfig(), active_epoch=1)
        anchor_shift, feats_shift = scaler_shifted.fit_and_transform(shifted_samples, profile_epoch=1)

        self.assertLess(abs(Decimal(anchor_base.temp_std) - Decimal(anchor_shift.temp_std)), Decimal("1e-7"))
        for fa, fb in zip(feats_base, feats_shift):
            self.assertLess(abs(Decimal(fa.temp_z) - Decimal(fb.temp_z)), Decimal("1e-7"))
            self.assertLess(abs(Decimal(fa.caramel_signal) - Decimal(fb.caramel_signal)), Decimal("1e-7"))

    def test_zero_variance_and_empty_lot_guards(self) -> None:
        empty_anchor, empty_feats = self.scaler.fit_and_transform((), profile_epoch=1)
        self.assertTrue(empty_anchor.is_empty)
        self.assertEqual(empty_anchor.sample_count, 0)
        self.assertEqual(empty_feats, ())

        const_samples = self._build_samples(constant=True)
        const_anchor, const_feats = self.scaler.fit_and_transform(const_samples, profile_epoch=1)
        self.assertFalse(const_anchor.is_empty)
        self.assertIn("bean_temp_c", const_anchor.zero_variance_features)
        self.assertIn("exhaust_airflow_cfm", const_anchor.zero_variance_features)
        self.assertIn("rate_of_rise_cpm", const_anchor.zero_variance_features)
        for feat in const_feats:
            self.assertEqual(Decimal(feat.temp_z), Decimal("0"))
            self.assertEqual(Decimal(feat.airflow_z), Decimal("0"))
            self.assertEqual(Decimal(feat.ror_z), Decimal("0"))

    def test_saturation_bounds_extreme_spike(self) -> None:
        points = [
            RoastTelemetryPoint("DRUM-A", "L1", idx * 100, 200.0 + idx * 0.1, 500.0, 9.0, 10.0)
            for idx in range(20)
        ]
        points.append(RoastTelemetryPoint("DRUM-SPIKE", "L1", 9999, 5000.0, 500.0, 9.0, 10.0))
        samples = self.intake.ingest_points(points, profile_epoch=1).accepted
        _, feats = self.scaler.fit_and_transform(samples, profile_epoch=1)
        bound = Decimal("6.0")
        for feat in feats:
            self.assertLess(abs(Decimal(feat.temp_z)), bound)

    def test_permutation_invariance_of_anchor_and_features(self) -> None:
        samples = self._build_samples()
        reversed_samples = tuple(reversed(samples))

        anchor_a, feats_a = self.scaler.fit_and_transform(samples, profile_epoch=1)
        scaler_b = CaramelCurveScaleService(ScaleConfig(), active_epoch=1)
        anchor_b, feats_b = scaler_b.fit_and_transform(reversed_samples, profile_epoch=1)

        self.assertEqual(anchor_a, anchor_b)
        self.assertEqual(feats_a, feats_b)

    def test_epoch_fencing_rejects_stale_anchor_and_resets_cache(self) -> None:
        samples = self._build_samples()
        anchor = self.scaler.fit_anchor(samples, profile_epoch=1)
        self.assertIsNotNone(self.scaler.cached_anchor)

        self.scaler.reset_epoch(2)
        self.assertEqual(self.scaler.active_epoch, 2)
        self.assertIsNone(self.scaler.cached_anchor)

        with self.assertRaises(ValueError):
            self.scaler.fit_anchor(samples, profile_epoch=1)
        with self.assertRaises(ValueError):
            self.scaler.transform_samples(samples, anchor)

    def test_anchor_and_feature_serialization(self) -> None:
        samples = self._build_samples()
        anchor, feats = self.scaler.fit_and_transform(samples, profile_epoch=1)
        anchor_dict = anchor.to_dict()
        feat_dict = feats[0].to_dict()
        self.assertEqual(anchor_dict["sample_count"], 4)
        self.assertIn("caramel_signal", feat_dict)


if __name__ == "__main__":
    unittest.main()
