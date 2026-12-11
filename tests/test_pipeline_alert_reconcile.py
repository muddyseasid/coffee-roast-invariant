"""End-to-end pipeline tests for alert isolation, lot reconciliation, and rollback."""

from __future__ import annotations

import time
import tracemalloc
import unittest

from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_parity_suite import RoastParitySuiteService


class TestAlertIsolationAndModelProtection(unittest.TestCase):
    """Alerted roasts must be isolated without training the formal model."""

    def setUp(self) -> None:
        self.suite = RoastParitySuiteService()

    def test_anomalous_lot_is_held_and_skips_optimizer(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(
            num_items=24, seed=2026, include_anomalous_drum=True
        )
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            before = pipe.optimizer.current_weights_tuple()
            out = pipe.ingest_batch("anom-lot", stream, expected_version=0, lot_key="LOT-1")
            after = pipe.optimizer.current_weights_tuple()
            self.assertIn("DRUM-D4", out["isolated_drums"])
            self.assertFalse(out["model_applied"])
            self.assertEqual(out["release_decision"]["decision"], "HOLD")
            # Formal model weights must remain untouched by the alerted lot.
            self.assertEqual(tuple(before), tuple(after))
            self.assertEqual(out["optimizer_step"]["step_index"], 0)
            self.assertFalse(out["checkpoint"]["model_applied"])
        finally:
            pipe.close()

    def test_clean_lot_releases_and_steps_optimizer_once(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(num_items=24, seed=1505)
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            out = pipe.ingest_batch("clean-lot", stream, expected_version=0, lot_key="LOT-2")
            self.assertTrue(out["model_applied"])
            self.assertEqual(out["release_decision"]["decision"], "RELEASE")
            self.assertEqual(out["optimizer_step"]["step_index"], 1)
        finally:
            pipe.close()

    def test_isolated_drum_excluded_from_committed_reduction(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(
            num_items=24, seed=2026, include_anomalous_drum=True
        )
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            out = pipe.ingest_batch("iso-lot", stream, expected_version=0, lot_key="LOT-3")
            clean_count = len([p for p in stream if p.drum_id != "DRUM-D4"])
            self.assertEqual(out["reduction"]["active_count"], clean_count)
            self.assertNotIn("DRUM-D4", out["reduction"]["per_drum_caramel"])
        finally:
            pipe.close()


class TestSplitBatchReconciliation(unittest.TestCase):
    """Split micro-batch commits must reconcile with one whole-batch commit."""

    def setUp(self) -> None:
        self.suite = RoastParitySuiteService()

    def test_reconcile_under_large_bean_temp_baseline_offset(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(num_items=32, seed=1505)
        for offset in (0.0, 1e8, 1e9):
            report = self.suite.run_split_batch_reconcile(
                stream, chunk_size=4, baseline_offset=offset
            )
            self.assertTrue(report.reconciled, msg=f"{offset}: {report.mismatches}")
            self.assertEqual(report.whole_digest, report.split_digest)

    def test_reconcile_across_chunk_sizes_and_seeds(self) -> None:
        for seed in (1, 42, 777):
            stream = self.suite.generate_synthetic_roast_stream(num_items=24, seed=seed)
            for chunk in (1, 3, 8, 24):
                report = self.suite.run_split_batch_reconcile(
                    stream, chunk_size=chunk, baseline_offset=1e9
                )
                self.assertTrue(
                    report.reconciled, msg=f"seed={seed} chunk={chunk}: {report.mismatches}"
                )

    def test_split_anomalous_lot_matches_whole_lot(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(
            num_items=24, seed=2026, include_anomalous_drum=True
        )
        whole = RoastBatchPipeline(db_path=":memory:")
        try:
            whole_out = whole.ingest_batch("w", stream, expected_version=0, lot_key="L")
        finally:
            whole.close()

        split = RoastBatchPipeline(db_path=":memory:")
        try:
            offsets = list(range(0, len(stream), 6))
            last = None
            for index, offset in enumerate(offsets):
                last = split.ingest_batch(
                    f"s-{offset}",
                    stream[offset : offset + 6],
                    expected_version=index,
                    lot_key="L",
                    finalize_lot=index == len(offsets) - 1,
                )
            assert last is not None
            self.assertEqual(
                last["checkpoint"]["reduction_digest"], whole_out["reduction"]["digest"]
            )
            self.assertEqual(
                tuple(last["checkpoint"]["weights"]), tuple(whole_out["checkpoint"]["weights"])
            )
            self.assertEqual(
                last["release_decision"]["decision"],
                whole_out["release_decision"]["decision"],
            )
        finally:
            split.close()


    def test_mid_lot_anomaly_isolated_only_at_finalization(self) -> None:
        """An anomaly appearing in a later micro-batch must reconcile with whole.

        The two micro-batches use non-overlapping tick timestamps so their
        canonical keys never collide; the intermediate checkpoint must not
        tombstone any drum before the authoritative whole-lot final decision.
        """
        from coffee_roast_invariant.roaster_drum_intake import RoastTelemetryPoint

        clean = self.suite.generate_synthetic_roast_stream(num_items=16, seed=1505)
        base_hot = self.suite.generate_synthetic_roast_stream(num_items=16, seed=4242)
        max_tick = max(point.tick_ms for point in clean)
        hot = [
            RoastTelemetryPoint(
                point.drum_id,
                point.lot_code,
                max_tick + 500 + index * 500,
                248.0 if point.drum_id == "DRUM-D4" else point.bean_temp_c,
                point.exhaust_airflow_cfm,
                24.0 if point.drum_id == "DRUM-D4" else point.rate_of_rise_cpm,
                195.0 if point.drum_id == "DRUM-D4" else point.first_crack_offset_s,
                point.batch_weight_kg,
            )
            for index, point in enumerate(base_hot)
        ]
        whole_stream = list(clean) + list(hot)

        whole = RoastBatchPipeline(db_path=":memory:")
        try:
            whole_out = whole.ingest_batch("whole", whole_stream, expected_version=0, lot_key="L")
        finally:
            whole.close()

        split = RoastBatchPipeline(db_path=":memory:")
        try:
            mid = split.ingest_batch(
                "mid", clean, expected_version=0, lot_key="L", finalize_lot=False
            )
            final = split.ingest_batch(
                "final", hot, expected_version=1, lot_key="L", finalize_lot=True
            )
            # The intermediate checkpoint stays observational and model-neutral.
            self.assertFalse(mid["model_applied"])
            self.assertEqual(
                final["checkpoint"]["reduction_digest"], whole_out["reduction"]["digest"]
            )
            self.assertEqual(
                tuple(final["checkpoint"]["weights"]),
                tuple(whole_out["checkpoint"]["weights"]),
            )
            self.assertEqual(
                final["isolated_drums"], whole_out["isolated_drums"]
            )
            self.assertIn("DRUM-D4", final["isolated_drums"])
            self.assertEqual(
                final["release_decision"]["decision"],
                whole_out["release_decision"]["decision"],
            )
        finally:
            split.close()


class TestRollbackRestoresReleaseState(unittest.TestCase):
    """Rollback must reinstate the original release/hold posture."""

    def setUp(self) -> None:
        self.suite = RoastParitySuiteService()

    def test_rollback_reinstates_quarantine_and_model_checkpoint(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(
            num_items=24, seed=2026, include_anomalous_drum=True
        )
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            held = pipe.ingest_batch("held-lot", stream, expected_version=0, lot_key="L")
            self.assertIn("DRUM-D4", held["scorch_verdict"]["quarantined_drums"])
            clean = self.suite.generate_synthetic_roast_stream(num_items=16, seed=99)
            pipe.ingest_batch("next-lot", clean, expected_version=1, lot_key="L2")

            rb = pipe.rollback_version(1)
            self.assertEqual(rb["restored_version"], 1)
            self.assertEqual(rb["restored_release"]["decision"], "HOLD")
            self.assertIn("DRUM-D4", rb["restored_release"]["quarantined_drums"])
            # Gate quarantine must be re-armed to the restored posture.
            self.assertIn("DRUM-D4", pipe.scorch_gate.quarantined_drums)
            # Optimizer returns to the held checkpoint (which never trained).
            self.assertEqual(
                tuple(pipe.optimizer.current_weights_tuple()),
                tuple(held["checkpoint"]["weights"]),
            )
        finally:
            pipe.close()


class TestThousandPointBudget(unittest.TestCase):
    """A 1000-point ingest must stay within the legacy time and memory ceiling."""

    def test_thousand_point_ingest_within_budget(self) -> None:
        suite = RoastParitySuiteService()
        stream = suite.generate_synthetic_roast_stream(num_items=1000, seed=1505)
        tracemalloc.start()
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            tracemalloc.reset_peak()
            start = time.perf_counter()
            out = pipe.ingest_batch("bulk-1000", stream, expected_version=0, lot_key="BULK")
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            pipe.close()
            tracemalloc.stop()
        peak_kib = peak_bytes / 1024.0
        self.assertEqual(out["reduction"]["active_count"], 1000)
        # Legacy single-ingest baseline was ~100 ms / ~1730 KiB; keep headroom.
        self.assertLess(elapsed_ms, 400.0)
        self.assertLess(peak_kib, 4096.0)


if __name__ == "__main__":
    unittest.main()
