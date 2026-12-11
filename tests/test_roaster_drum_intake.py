"""Unit tests for roaster_drum_intake telemetry validation and bucketing."""

from __future__ import annotations

import math
import unittest

from coffee_roast_invariant.roaster_drum_intake import (
    IntakePolicy,
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)


class TestRoasterDrumIntake(unittest.TestCase):
    """Verify intake filtering, causal cutoff, deduplication, and radix bucketing."""

    def setUp(self) -> None:
        self.service = RoasterDrumIntakeService()

    def _make_point(
        self,
        drum_id: str = "drum-a1",
        lot_code: str = "eth-01",
        tick_ms: int = 1000,
        temp: float = 198.5,
        airflow: float = 540.0,
        ror: float = 9.2,
        crack: float = 12.0,
        weight: float = 15.0,
        is_padding: bool = False,
        drum_idle: bool = False,
    ) -> RoastTelemetryPoint:
        return RoastTelemetryPoint(
            drum_id=drum_id,
            lot_code=lot_code,
            tick_ms=tick_ms,
            bean_temp_c=temp,
            exhaust_airflow_cfm=airflow,
            rate_of_rise_cpm=ror,
            first_crack_offset_s=crack,
            batch_weight_kg=weight,
            is_padding=is_padding,
            drum_idle=drum_idle,
        )

    def test_padding_idle_and_non_finite_isolation(self) -> None:
        points = [
            self._make_point(tick_ms=1000),
            self._make_point(tick_ms=2000, is_padding=True),
            self._make_point(tick_ms=3000, drum_idle=True),
            self._make_point(tick_ms=4000, temp=math.nan),
            self._make_point(tick_ms=5000, airflow=math.inf),
            self._make_point(tick_ms=6000, ror=-math.inf),
        ]
        report = self.service.ingest_points(points, profile_epoch=1)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.accepted[0].tick_ms, 1000)
        self.assertEqual(report.dropped_padding, 1)
        self.assertEqual(report.dropped_idle, 1)
        self.assertEqual(report.dropped_non_finite, 3)

    def test_causal_cutoff_blocks_future_ticks(self) -> None:
        points = [
            self._make_point(tick_ms=1000, temp=185.0),
            self._make_point(tick_ms=2000, temp=196.0),
            self._make_point(tick_ms=3000, temp=212.0),
            self._make_point(tick_ms=4000, temp=220.0),
        ]
        policy = IntakePolicy(causal_cutoff_ms=2000, reject_future_ticks=True)
        report = self.service.ingest_points(points, policy=policy, profile_epoch=1)
        self.assertEqual([item.tick_ms for item in report.accepted], [1000, 2000])
        self.assertEqual(report.dropped_future_causal, 2)

    def test_out_of_range_and_empty_identifiers_rejected(self) -> None:
        points = [
            self._make_point(tick_ms=1000, temp=350.0),
            self._make_point(tick_ms=2000, airflow=-10.0),
            self._make_point(tick_ms=3000, weight=0.0),
            self._make_point(tick_ms=-5, temp=195.0),
            self._make_point(drum_id="   ", tick_ms=4000),
            self._make_point(tick_ms=5000, temp=201.0),
        ]
        report = self.service.ingest_points(points, profile_epoch=1)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.accepted[0].tick_ms, 5000)
        self.assertEqual(report.dropped_out_of_range, 5)

    def test_duplicate_deduplication_is_order_independent(self) -> None:
        dup_a = self._make_point(drum_id="DRUM-A1", lot_code="LOT-1", tick_ms=1500, temp=198.2)
        dup_b = self._make_point(drum_id="drum-a1", lot_code="lot-1", tick_ms=1500, temp=198.9)
        other = self._make_point(drum_id="DRUM-B2", lot_code="LOT-1", tick_ms=1000, temp=194.0)

        rep_forward = self.service.ingest_points([dup_a, other, dup_b])
        rep_reverse = self.service.ingest_points([dup_b, dup_a, other])

        self.assertEqual(rep_forward.accepted, rep_reverse.accepted)
        self.assertEqual(rep_forward.dropped_duplicate_keys, 1)
        self.assertEqual(rep_reverse.dropped_duplicate_keys, 1)

    def test_radix_bucketing_and_partition_stability(self) -> None:
        points = [
            self._make_point(drum_id=f"DRUM-{idx % 4}", lot_code="LOT-9", tick_ms=idx * 500)
            for idx in range(16)
        ]
        report = self.service.ingest_points(points, policy=IntakePolicy(shard_radix=8))
        partitions = self.service.partition_by_radix(report.accepted)
        total_partitioned = sum(len(items) for items in partitions.values())
        self.assertEqual(total_partitioned, 16)
        for sample in report.accepted:
            expected_bucket = self.service.compute_radix_bucket(
                sample.drum_id, sample.lot_code, sample.tick_ms, 8
            )
            self.assertEqual(sample.radix_bucket, expected_bucket)

    def test_filter_causal_window_and_from_dict(self) -> None:
        raw = {
            "drum_id": "drum-c3",
            "lot_code": "col-02",
            "tick_ms": 2500,
            "bean_temp_c": 203.5,
            "exhaust_airflow_cfm": 510.0,
            "rate_of_rise_cpm": 7.4,
            "first_crack_offset_s": 22.0,
        }
        pt = RoastTelemetryPoint.from_dict(raw)
        rep = self.service.ingest_points([pt, self._make_point(tick_ms=1000)])
        filtered = self.service.filter_causal_window(rep.accepted, cutoff_ms=1500)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].tick_ms, 1000)


if __name__ == "__main__":
    unittest.main()
