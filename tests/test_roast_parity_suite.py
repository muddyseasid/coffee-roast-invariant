"""Unit tests for roast_parity_suite six-mode parity, fault replay, and benchmark."""

from __future__ import annotations

import unittest

from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_parity_suite import RoastParitySuiteService


class TestRoastParitySuite(unittest.TestCase):
    """Verify six-mode batch invariance, pipeline rollback fencing, and bounded benchmark."""

    def setUp(self) -> None:
        self.suite = RoastParitySuiteService()

    def test_six_mode_parity_matches_all_modes(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(num_items=32, seed=1505)
        report = self.suite.run_six_mode_parity(stream, micro_batch_size=4, seed=1505)
        self.assertTrue(report.all_matched, msg=f"Mismatches: {report.mismatches}")
        self.assertEqual(len(report.modes), 6)
        mode_names = {item.mode for item in report.modes}
        self.assertEqual(
            mode_names,
            {"full_batch", "single", "micro_batch", "shuffled", "sharded", "padded"},
        )

    def test_six_mode_parity_with_anomalous_drum_quarantine(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(
            num_items=24, seed=2026, include_anomalous_drum=True
        )
        report = self.suite.run_six_mode_parity(stream, micro_batch_size=3, seed=2026)
        self.assertTrue(report.all_matched)
        for mode_res in report.modes:
            self.assertEqual(mode_res.quarantined_drums, report.modes[0].quarantined_drums)

    def test_fault_replay_passes_all_invariants(self) -> None:
        report = self.suite.run_fault_replay(db_path=":memory:")
        self.assertTrue(report.six_mode_parity_ok)
        self.assertTrue(report.shift_invariance_ok)
        self.assertTrue(report.causal_cutoff_ok)
        self.assertTrue(report.idempotent_replay_ok)
        self.assertTrue(report.optimistic_conflict_fenced)
        self.assertTrue(report.late_retraction_ok)
        self.assertTrue(report.rollback_fencing_ok)
        self.assertTrue(report.extreme_score_safe)
        self.assertTrue(report.all_passed)

    def test_pipeline_rollback_fences_downstream_modules(self) -> None:
        stream = self.suite.generate_synthetic_roast_stream(num_items=24, seed=1505)
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            v1 = pipe.ingest_batch("pipe-v1", stream[:12], expected_version=0)
            pipe.ingest_batch("pipe-v2", stream[12:], expected_version=1)
            pipe.optimizer.stage_gradient(
                pipe.reducer.reduce_all(model_weights=pipe.optimizer.current_weights_tuple())
            )
            self.assertEqual(pipe.optimizer.staged_count, 1)

            rb = pipe.rollback_version(1)
            self.assertEqual(rb["new_profile_epoch"], 2)
            self.assertEqual(pipe.scaler.active_epoch, 2)
            self.assertEqual(pipe.reducer.active_epoch, 2)
            self.assertEqual(pipe.optimizer.active_epoch, 2)
            self.assertEqual(pipe.scorch_gate.active_epoch, 2)
            self.assertEqual(pipe.optimizer.staged_count, 0)
            self.assertEqual(
                tuple(pipe.optimizer.current_weights_tuple()),
                tuple(v1["checkpoint"]["weights"]),
            )
        finally:
            pipe.close()

    def test_benchmark_reports_throughput_latency_and_bounded_memory(self) -> None:
        bench = self.suite.run_benchmark(num_items=80, batch_size=20, seed=1505)
        self.assertEqual(bench.total_items, 80)
        self.assertEqual(bench.batches_run, 4)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertLess(bench.peak_memory_kib, 32768.0)
        self.assertTrue(len(bench.final_digest) == 64)

    def test_synthetic_generator_is_deterministic(self) -> None:
        s1 = self.suite.generate_synthetic_roast_stream(num_items=16, seed=777)
        s2 = self.suite.generate_synthetic_roast_stream(num_items=16, seed=777)
        self.assertEqual(s1, s2)


if __name__ == "__main__":
    unittest.main()
