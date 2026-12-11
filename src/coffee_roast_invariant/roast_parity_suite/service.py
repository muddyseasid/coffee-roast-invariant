"""Six-mode invariance verifier, fault replay harness, and memory-bounded benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Sequence

from coffee_roast_invariant.bean_lot_reducer import BeanLotReducerService
from coffee_roast_invariant.caramel_curve_scale import CaramelCurveScaleService
from coffee_roast_invariant.maillard_step_opt import MaillardStepOptService
from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_ckpt_store import IdempotencyConflictError, VersionConflictError
from coffee_roast_invariant.roast_parity_suite.contracts import (
    BenchReport,
    FaultReplayReport,
    ParityModeResult,
    ParitySuiteReport,
    SplitBatchReconcileReport,
)
from coffee_roast_invariant.roaster_drum_intake import (
    IntakePolicy,
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)
from coffee_roast_invariant.scorch_anomaly_gate import ScorchAnomalyGateService


class RoastParitySuiteService:
    """Verifies six-mode batch invariance, recovery fencing, and bounded memory."""

    @staticmethod
    def generate_synthetic_roast_stream(
        num_items: int = 48,
        seed: int = 1505,
        include_anomalous_drum: bool = False,
    ) -> list[RoastTelemetryPoint]:
        """Generate realistic multi-drum hot-air coffee roast telemetry streams."""
        rng = random.Random(seed)
        drums = ("DRUM-A1", "DRUM-B2", "DRUM-C3", "DRUM-D4")
        lots = ("ETH-YIRG-01", "COL-HUIL-02", "GUA-ANTI-03")
        points: list[RoastTelemetryPoint] = []
        for idx in range(num_items):
            drum, lot = drums[idx % 4], lots[idx % 3]
            ratio = (idx % 24) / 24.0
            temp = 178.0 + 36.0 * ratio + rng.uniform(-1.2, 1.2)
            airflow = 520.0 + 95.0 * (1.0 - ratio) + rng.uniform(-8.0, 8.0)
            ror = 11.5 - 6.0 * ratio + rng.uniform(-0.4, 0.4)
            crack = max(0.0, (ratio - 0.55) * 140.0)
            if include_anomalous_drum and drum == "DRUM-D4":
                temp, airflow, ror, crack = 248.0 + rng.uniform(0.5, 2.0), 190.0 + rng.uniform(-3.0, 3.0), 24.0, 195.0
            points.append(
                RoastTelemetryPoint(
                    drum, lot, 10_000 + idx * 500, round(temp, 4), round(airflow, 4),
                    round(ror, 4), round(crack, 4), 12.0 + float((idx % 3) * 3),
                )
            )
        return points

    @staticmethod
    def _run_staged_mode(mode_name: str, chunks: Sequence[Sequence[RoastTelemetryPoint]]) -> ParityModeResult:
        pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            for chunk in chunks:
                pipe.stage_micro_batch(chunk)
            out = pipe.commit_staged_batch(batch_key=f"parity-{mode_name}", expected_version=0)
            red, opt, verd = out["reduction"], out["optimizer_step"], out["scorch_verdict"]
            w = tuple(str(val) for val in opt["weights_after"])
            return ParityModeResult(
                mode_name, int(red["active_count"]), str(red["caramelization_index"]),
                str(red["digest"]), (w[0], w[1], w[2], w[3]), str(opt["weight_digest"]),
                tuple(verd["quarantined_drums"]),
            )
        finally:
            pipe.close()

    @staticmethod
    def _run_sharded_mode(points: Sequence[RoastTelemetryPoint]) -> ParityModeResult:
        intake = RoasterDrumIntakeService()
        report = intake.ingest_points(points, profile_epoch=1)
        _, scaled = CaramelCurveScaleService(active_epoch=1).fit_and_transform(report.accepted, profile_epoch=1)

        # Mirror the pipeline's scorch isolation: preview the full snapshot to
        # identify quarantined drums, then re-reduce on the clean samples so the
        # sharded topology reconciles exactly with the staged pipeline modes.
        opt_preview = MaillardStepOptService(active_epoch=1)
        preview_reducer = BeanLotReducerService(active_epoch=1)
        preview_reducer.stage_features(scaled, profile_epoch=1)
        preview_snap = preview_reducer.reduce_all(model_weights=opt_preview.current_weights_tuple())
        preview_verdict = ScorchAnomalyGateService(active_epoch=1).preview_snapshot(preview_snap)
        isolated = set(preview_verdict.quarantined_drums)
        clean_scaled = [feat for feat in scaled if feat.drum_id not in isolated]

        by_bucket: dict[int, list] = {}
        for feat in clean_scaled:
            by_bucket.setdefault(feat.radix_bucket, []).append(feat)
        opt = MaillardStepOptService(active_epoch=1)
        cur_w = opt.current_weights_tuple()
        shard_aggs = []
        for bid in range(intake.default_policy.shard_radix):
            worker = BeanLotReducerService(active_epoch=1)
            worker.stage_features(by_bucket.get(bid, []), profile_epoch=1)
            shard_aggs.append(worker.reduce_bucket(bid, model_weights=cur_w))
        snap = BeanLotReducerService(active_epoch=1).merge_aggregates(shard_aggs, profile_epoch=1, retracted_count=0)
        # Isolated roasts must not train the formal model, matching the
        # pipeline's optimizer noop on quarantined batches.
        if isolated:
            step = opt.noop_step(profile_epoch=1)
        else:
            step = opt.apply_step(profile_epoch=1, snapshot=snap)
        verd = ScorchAnomalyGateService(active_epoch=1).evaluate_snapshot(snap)
        return ParityModeResult(
            "sharded", snap.active_count, snap.caramelization_index, snap.digest,
            step.weights_after, step.weight_digest, tuple(sorted(set(verd.quarantined_drums) | isolated)),
        )

    def run_six_mode_parity(
        self, points: Sequence[RoastTelemetryPoint], micro_batch_size: int = 5, seed: int = 1505
    ) -> ParitySuiteReport:
        """Compare single, micro, full, shuffled, sharded, and padded executions."""
        base = list(points)
        step = max(1, int(micro_batch_size))
        shuffled = list(base)
        random.Random(seed + 77).shuffle(shuffled)

        padded: list[RoastTelemetryPoint] = []
        for idx, pt in enumerate(base):
            padded.append(pt)
            if idx % 3 == 0:
                padded.append(RoastTelemetryPoint("PAD-00", "PAD", idx, 999.0, 0.0, 0.0, 0.0, is_padding=True))
            if idx % 4 == 0:
                padded.append(RoastTelemetryPoint("IDLE-00", "IDLE", idx, 200.0, 400.0, 0.0, 0.0, drum_idle=True))
            if idx % 5 == 0:
                padded.append(RoastTelemetryPoint("NAN-00", "BAD", idx, math.nan, math.inf, 0.0, 0.0))

        results = [
            self._run_staged_mode("full_batch", [base]),
            self._run_staged_mode("single", [[pt] for pt in base]),
            self._run_staged_mode("micro_batch", [base[i : i + step] for i in range(0, len(base), step)]),
            self._run_staged_mode("shuffled", [shuffled[i : i + step] for i in range(0, len(shuffled), step)]),
            self._run_sharded_mode(base),
            self._run_staged_mode("padded", [padded]),
        ]
        ref = results[0]
        mismatches = [
            f"{r.mode}:{r.reduction_digest}!={ref.reduction_digest}"
            for r in results[1:]
            if (r.active_count, r.caramelization_index, r.reduction_digest, r.final_weights, r.weight_digest, r.quarantined_drums)
            != (ref.active_count, ref.caramelization_index, ref.reduction_digest, ref.final_weights, ref.weight_digest, ref.quarantined_drums)
        ]
        return ParitySuiteReport(not mismatches, ref.mode, ref.reduction_digest, ref.final_weights, tuple(results), tuple(mismatches))

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayReport:
        """Run end-to-end verification of parity, numerical stability, retraction, and rollback."""
        stream = self.generate_synthetic_roast_stream(num_items=32, seed=1505)
        parity = self.run_six_mode_parity(stream, micro_batch_size=4, seed=1505)

        unbounded = RoasterDrumIntakeService(IntakePolicy(enforce_temp_bounds=False, shard_radix=8))
        base_s = unbounded.ingest_points(stream, profile_epoch=1).accepted
        shifted = [
            RoastTelemetryPoint(p.drum_id, p.lot_code, p.tick_ms, p.bean_temp_c + 1e8, p.exhaust_airflow_cfm, p.rate_of_rise_cpm, p.first_crack_offset_s, p.batch_weight_kg)
            for p in stream
        ]
        _, sc_a = CaramelCurveScaleService(active_epoch=1).fit_and_transform(base_s, profile_epoch=1)
        _, sc_b = CaramelCurveScaleService(active_epoch=1).fit_and_transform(unbounded.ingest_points(shifted, profile_epoch=1).accepted, profile_epoch=1)
        shift_ok = all(abs(Decimal(a.temp_z) - Decimal(b.temp_z)) < Decimal("1e-7") for a, b in zip(sc_a, sc_b))

        cutoff = stream[15].tick_ms
        causal_in = RoasterDrumIntakeService()
        causal_ok = (
            causal_in.ingest_points(stream[:16], policy=IntakePolicy(causal_cutoff_ms=cutoff), profile_epoch=1).accepted
            == causal_in.ingest_points(stream, policy=IntakePolicy(causal_cutoff_ms=cutoff), profile_epoch=1).accepted
        )

        pipe = RoastBatchPipeline(db_path=db_path)
        try:
            b1 = pipe.ingest_batch("replay-batch-1", stream[:16], expected_version=0)
            rep = pipe.ingest_batch("replay-batch-1", stream[:16], expected_version=0)
            conflict_ok = False
            try:
                pipe.ingest_batch("replay-batch-1", stream[16:], expected_version=1)
            except IdempotencyConflictError:
                conflict_ok = True
            idem_ok = bool(b1["committed"]) and bool(rep["idempotent_replay"]) and conflict_ok

            opt_lock_ok = False
            try:
                pipe.ingest_batch("replay-stale-ver", stream[16:], expected_version=0)
            except VersionConflictError:
                opt_lock_ok = True

            pipe.ingest_batch("replay-batch-2", stream[16:], expected_version=1)
            ret = pipe.retract_drum_lot("DRUM-D4", reason="probe_fault")
            retract_ok = ret["updated_reduction"]["active_count"] == len([p for p in stream[16:] if p.drum_id != "DRUM-D4"])

            rb = pipe.rollback_version(1)
            stale_fenced = False
            try:
                pipe.scaler.fit_anchor(base_s, profile_epoch=1)
            except ValueError:
                stale_fenced = True
            rb_ok = (
                rb["restored_version"] == 1
                and rb["new_profile_epoch"] == 2
                and tuple(rb["optimizer_state"]["weights"]) == tuple(b1["checkpoint"]["weights"])
                and stale_fenced
            )
        finally:
            pipe.close()

        ext_w = ScorchAnomalyGateService(active_epoch=1).safe_normalized_weights({"DRUM-A1": 950.0, "DRUM-B2": -950.0, "DRUM-C3": 949.5})
        w_sum = sum(ext_w.values(), Decimal("0"))
        ext_ok = abs(w_sum - Decimal("1")) < Decimal("1e-12") and all(Decimal("0") <= v <= Decimal("1") for v in ext_w.values())

        all_ok = all((parity.all_matched, shift_ok, causal_ok, idem_ok, opt_lock_ok, retract_ok, rb_ok, ext_ok))
        return FaultReplayReport(
            parity.all_matched, shift_ok, causal_ok, idem_ok, opt_lock_ok, retract_ok, rb_ok, ext_ok, all_ok,
            {"parity_digest": parity.reference_digest, "parity_modes": len(parity.modes), "extreme_weight_sum": str(w_sum)},
        )

    def run_split_batch_reconcile(
        self,
        points: Sequence[RoastTelemetryPoint],
        chunk_size: int = 4,
        baseline_offset: float = 0.0,
    ) -> SplitBatchReconcileReport:
        """Assert split micro-batch commits reconcile with one whole-batch commit.

        The same telemetry is ingested twice on independent pipelines: once as a
        single whole batch and once as sequential micro-batch commits. The
        epoch-wide scale accumulator must make the final reduction digest,
        caramelization index, and optimizer weights identical, including when a
        large constant bean-temperature baseline offset is applied while the
        exhaust airflow stays unchanged.
        """
        step = max(1, int(chunk_size))
        shifted = [
            RoastTelemetryPoint(
                p.drum_id, p.lot_code, p.tick_ms, p.bean_temp_c + baseline_offset,
                p.exhaust_airflow_cfm, p.rate_of_rise_cpm, p.first_crack_offset_s,
                p.batch_weight_kg, p.is_padding, p.drum_idle, p.profile_epoch,
            )
            for p in points
        ]

        whole_pipe = RoastBatchPipeline(db_path=":memory:")
        try:
            whole_out = whole_pipe.ingest_batch(
                "reconcile-whole", shifted, expected_version=0, lot_key="reconcile-lot"
            )
            whole_red = whole_out["reduction"]
            whole_weights = tuple(str(v) for v in whole_out["optimizer_step"]["weights_after"])
        finally:
            whole_pipe.close()

        split_pipe = RoastBatchPipeline(db_path=":memory:")
        split_versions = 0
        try:
            expected = 0
            final_record = None
            chunk_offsets = list(range(0, len(shifted), step))
            for index, offset in enumerate(chunk_offsets):
                chunk = shifted[offset : offset + step]
                is_final = index == len(chunk_offsets) - 1
                out = split_pipe.ingest_batch(
                    f"reconcile-split-{offset}", chunk, expected_version=expected,
                    lot_key="reconcile-lot", finalize_lot=is_final,
                )
                expected = int(out["version"])
                split_versions += 1
                final_record = out["checkpoint"]
            split_weights = tuple(split_pipe.optimizer.current_weights_tuple())
        finally:
            split_pipe.close()

        assert final_record is not None
        split_digest = str(final_record["reduction_digest"])
        split_caramel = str(final_record["caramelization_index"])
        split_active = int(final_record["active_count"])

        mismatches: list[str] = []
        if whole_red["digest"] != split_digest:
            mismatches.append(f"digest:{whole_red['digest']}!={split_digest}")
        if whole_red["caramelization_index"] != split_caramel:
            mismatches.append(
                f"caramelization_index:{whole_red['caramelization_index']}!={split_caramel}"
            )
        if whole_weights != split_weights:
            mismatches.append(f"weights:{whole_weights}!={split_weights}")
        if whole_red["active_count"] != split_active:
            mismatches.append(
                f"active_count:{whole_red['active_count']}!={split_active}"
            )

        return SplitBatchReconcileReport(
            reconciled=not mismatches,
            total_samples=len(shifted),
            baseline_offset=float(baseline_offset),
            whole_digest=str(whole_red["digest"]),
            split_digest=split_digest,
            whole_caramelization_index=str(whole_red["caramelization_index"]),
            split_caramelization_index=split_caramel,
            whole_weights=whole_weights,
            split_weights=split_weights,
            split_versions=split_versions,
            mismatches=tuple(mismatches),
        )

    def run_benchmark(self, num_items: int = 300, batch_size: int = 30, seed: int = 1505) -> BenchReport:
        """Benchmark throughput, P95 batch latency, and tracemalloc peak memory."""
        safe_n, safe_b = max(1, int(num_items)), max(1, int(batch_size))
        stream = self.generate_synthetic_roast_stream(num_items=safe_n, seed=seed)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        pipe = RoastBatchPipeline(db_path=":memory:")
        latencies: list[float] = []
        final_digest = ""
        t0 = time.perf_counter()
        try:
            for b_idx, offset in enumerate(range(0, len(stream), safe_b)):
                bt0 = time.perf_counter()
                out = pipe.ingest_batch(f"bench-batch-{b_idx}", stream[offset : offset + safe_b], expected_version=b_idx)
                latencies.append((time.perf_counter() - bt0) * 1000.0)
                final_digest = str(out["reduction"]["digest"])
        finally:
            pipe.close()

        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
        return BenchReport(
            safe_n, safe_b, len(latencies), elapsed_ms, safe_n / (elapsed_ms / 1000.0),
            sorted_lat[p95_idx] if sorted_lat else 0.0, peak_bytes / 1024.0, final_digest,
        )
