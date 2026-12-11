"""Unit tests for bean_lot_reducer radix-bucketed Decimal pairwise reduction."""

from __future__ import annotations

import random
import unittest

from coffee_roast_invariant.bean_lot_reducer import (
    BeanLotReducerService,
    ReducerConfig,
)
from coffee_roast_invariant.caramel_curve_scale import CaramelCurveScaleService
from coffee_roast_invariant.roaster_drum_intake import (
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)


class TestBeanLotReducer(unittest.TestCase):
    """Verify exact batch/order/shard invariance and late-drum retraction."""

    def _build_scaled_features(self, count: int = 24):
        intake = RoasterDrumIntakeService()
        scaler = CaramelCurveScaleService(active_epoch=1)
        drums = ("DRUM-A1", "DRUM-B2", "DRUM-C3", "DRUM-D4")
        points = [
            RoastTelemetryPoint(
                drum_id=drums[idx % 4],
                lot_code=f"LOT-{idx % 2}",
                tick_ms=5000 + idx * 400,
                bean_temp_c=185.0 + idx * 1.1,
                exhaust_airflow_cfm=560.0 - idx * 3.0,
                rate_of_rise_cpm=11.0 - idx * 0.2,
                first_crack_offset_s=float(max(0, idx - 10) * 8),
                batch_weight_kg=12.0 + float((idx % 3) * 2),
            )
            for idx in range(count)
        ]
        samples = intake.ingest_points(points, profile_epoch=1).accepted
        _, scaled = scaler.fit_and_transform(samples, profile_epoch=1)
        return scaled

    def test_single_micro_full_batch_equivalence(self) -> None:
        features = self._build_scaled_features(24)

        full_reducer = BeanLotReducerService(ReducerConfig(), active_epoch=1)
        full_reducer.stage_features(features, profile_epoch=1)
        snap_full = full_reducer.reduce_all()

        micro_reducer = BeanLotReducerService(ReducerConfig(), active_epoch=1)
        for offset in range(0, len(features), 4):
            micro_reducer.stage_features(features[offset : offset + 4], profile_epoch=1)
        snap_micro = micro_reducer.reduce_all()

        single_reducer = BeanLotReducerService(ReducerConfig(), active_epoch=1)
        for feat in features:
            single_reducer.stage_features([feat], profile_epoch=1)
        snap_single = single_reducer.reduce_all()

        self.assertEqual(snap_full.digest, snap_micro.digest)
        self.assertEqual(snap_full.digest, snap_single.digest)
        self.assertEqual(snap_full.grad_vector, snap_single.grad_vector)
        self.assertEqual(snap_full.caramelization_index, snap_micro.caramelization_index)

    def test_shuffled_and_sharded_merge_invariance(self) -> None:
        features = list(self._build_scaled_features(24))

        ref_reducer = BeanLotReducerService(active_epoch=1)
        ref_reducer.stage_features(features, profile_epoch=1)
        snap_ref = ref_reducer.reduce_all()

        shuffled = list(features)
        random.Random(99).shuffle(shuffled)
        shuf_reducer = BeanLotReducerService(active_epoch=1)
        shuf_reducer.stage_features(shuffled, profile_epoch=1)
        snap_shuf = shuf_reducer.reduce_all()

        shard_aggs = []
        for bucket_id in range(8):
            worker = BeanLotReducerService(active_epoch=1)
            bucket_feats = [f for f in shuffled if f.radix_bucket == bucket_id]
            worker.stage_features(bucket_feats, profile_epoch=1)
            shard_aggs.append(worker.reduce_bucket(bucket_id))

        coord = BeanLotReducerService(active_epoch=1)
        snap_sharded = coord.merge_aggregates(list(reversed(shard_aggs)), profile_epoch=1)

        self.assertEqual(snap_ref.digest, snap_shuf.digest)
        self.assertEqual(snap_ref.digest, snap_sharded.digest)
        self.assertEqual(snap_ref.per_drum_caramel, snap_sharded.per_drum_caramel)

    def test_late_drum_retraction_and_tombstone_fence(self) -> None:
        features = self._build_scaled_features(24)
        reducer = BeanLotReducerService(active_epoch=1)
        reducer.stage_features(features, profile_epoch=1)
        removed = reducer.retract_lot_or_drum(drum_id="DRUM-D4")
        self.assertEqual(removed, 6)
        snap_after_retract = reducer.reduce_all()

        d4_late = [feat for feat in features if feat.drum_id == "DRUM-D4"]
        re_staged = reducer.stage_features(d4_late, profile_epoch=1)
        self.assertEqual(re_staged, 0)

        clean_reducer = BeanLotReducerService(active_epoch=1)
        clean_reducer.stage_features([f for f in features if f.drum_id != "DRUM-D4"], profile_epoch=1)
        snap_clean = clean_reducer.reduce_all()

        self.assertEqual(snap_after_retract.digest, snap_clean.digest)
        self.assertEqual(snap_after_retract.active_count, snap_clean.active_count)
        self.assertNotIn("DRUM-D4", snap_after_retract.per_drum_caramel)

    def test_empty_reduction_is_safe(self) -> None:
        reducer = BeanLotReducerService(active_epoch=1)
        snap = reducer.reduce_all()
        self.assertEqual(snap.active_count, 0)
        self.assertEqual(snap.caramelization_index, "0.000000000000")
        self.assertEqual(snap.grad_vector, ("0.000000000000",) * 4)

    def test_epoch_fencing_and_reset_clears_state(self) -> None:
        features = self._build_scaled_features(8)
        reducer = BeanLotReducerService(active_epoch=1)
        reducer.stage_features(features, profile_epoch=1)
        self.assertEqual(reducer.active_count, 8)

        reducer.reset_epoch(2)
        self.assertEqual(reducer.active_count, 0)
        self.assertEqual(reducer.retracted_count, 0)
        with self.assertRaises(ValueError):
            reducer.stage_features(features, profile_epoch=1)

    def test_merge_rejects_mismatched_shard_epoch(self) -> None:
        features = self._build_scaled_features(8)
        worker = BeanLotReducerService(active_epoch=1)
        worker.stage_features(features, profile_epoch=1)
        agg = worker.reduce_bucket(0)

        coord = BeanLotReducerService(active_epoch=2)
        with self.assertRaises(ValueError):
            coord.merge_aggregates([agg], profile_epoch=2)


if __name__ == "__main__":
    unittest.main()
