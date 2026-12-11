"""End-to-end orchestration pipeline connecting intake, scaling, reduction, optimization, gating, and checkpoints."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from coffee_roast_invariant.bean_lot_reducer import BeanLotReducerService, ReducerConfig
from coffee_roast_invariant.caramel_curve_scale import CaramelCurveScaleService, ScaleConfig
from coffee_roast_invariant.maillard_step_opt import MaillardStepOptService, OptimizerConfig
from coffee_roast_invariant.roast_ckpt_store import CheckpointStoreConfig, RoastCkptStoreService
from coffee_roast_invariant.roaster_drum_intake import (
    AcceptedRoastSample,
    IntakeBatchReport,
    IntakePolicy,
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)
from coffee_roast_invariant.scorch_anomaly_gate import ScorchAnomalyGateService, ScorchGateConfig


class RoastBatchPipeline:
    """Coordinates batch-invariant coffee roast processing and epoch-fenced rollbacks."""

    def __init__(
        self,
        db_path: str = ":memory:",
        json_mirror_path: str | None = None,
        intake_policy: IntakePolicy | None = None,
        scale_config: ScaleConfig | None = None,
        reducer_config: ReducerConfig | None = None,
        optimizer_config: OptimizerConfig | None = None,
        scorch_config: ScorchGateConfig | None = None,
    ) -> None:
        self.store = RoastCkptStoreService(CheckpointStoreConfig(db_path=db_path, json_mirror_path=json_mirror_path))
        active_ver, active_epoch = self.store.get_active_state()
        active_ckpt = self.store.get_checkpoint(active_ver)
        self.intake = RoasterDrumIntakeService(intake_policy or IntakePolicy())
        self.scaler = CaramelCurveScaleService(scale_config or ScaleConfig(), active_epoch=active_epoch)
        self.reducer = BeanLotReducerService(reducer_config or ReducerConfig(), active_epoch=active_epoch)
        self.optimizer = MaillardStepOptService(optimizer_config or OptimizerConfig(), active_epoch=active_epoch)
        self.scorch_gate = ScorchAnomalyGateService(scorch_config or ScorchGateConfig(), active_epoch=active_epoch)
        if active_ver > 0:
            self.optimizer.reset_to_checkpoint(active_epoch, active_ckpt.step_index, active_ckpt.weights)
            self.scorch_gate.reset_epoch(active_epoch, restored_baseline=active_ckpt.caramelization_index)
        self._staged_samples: dict[tuple[str, str, int], AcceptedRoastSample] = {}

    @property
    def active_epoch(self) -> int:
        return self.store.get_active_state()[1]

    @property
    def active_version(self) -> int:
        return self.store.get_active_state()[0]

    @staticmethod
    def compute_payload_hash(samples: Sequence[AcceptedRoastSample]) -> str:
        """Compute an order-independent SHA-256 fingerprint of accepted samples."""
        ordered = sorted(samples, key=lambda item: item.canonical_key)
        rows = [
            [
                s.drum_id, s.lot_code, s.tick_ms, round(s.bean_temp_c, 9),
                round(s.exhaust_airflow_cfm, 9), round(s.rate_of_rise_cpm, 9),
                round(s.first_crack_offset_s, 9), round(s.batch_weight_kg, 9),
            ]
            for s in ordered
        ]
        return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()

    def stage_micro_batch(
        self, points: Sequence[RoastTelemetryPoint], causal_cutoff_ms: int | None = None
    ) -> IntakeBatchReport:
        """Ingest and buffer canonical roast telemetry prior to committing a lot step."""
        epoch = self.active_epoch
        base = self.intake.default_policy
        policy = (
            base
            if causal_cutoff_ms is None
            else IntakePolicy(
                causal_cutoff_ms=causal_cutoff_ms, shard_radix=base.shard_radix,
                min_temp_c=base.min_temp_c, max_temp_c=base.max_temp_c,
                enforce_temp_bounds=base.enforce_temp_bounds, min_airflow_cfm=base.min_airflow_cfm,
                max_airflow_cfm=base.max_airflow_cfm, max_abs_ror_cpm=base.max_abs_ror_cpm,
                reject_future_ticks=base.reject_future_ticks,
            )
        )
        report = self.intake.ingest_points(points, policy=policy, profile_epoch=epoch)
        for sample in report.accepted:
            self._staged_samples[sample.canonical_key] = sample
        return report

    def commit_staged_batch(
        self,
        batch_key: str,
        expected_version: int | None = None,
        raw_severity_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Scale, reduce, step optimizer, gate anomalies, and commit staged samples."""
        active_ver, epoch = self.store.get_active_state()
        target_ver = active_ver if expected_version is None else int(expected_version)
        ordered = sorted(self._staged_samples.values(), key=lambda item: item.canonical_key)
        payload_hash = self.compute_payload_hash(ordered)

        anchor, scaled = self.scaler.fit_and_transform(ordered, profile_epoch=epoch)
        self.reducer.reset_epoch(epoch)
        self.reducer.stage_features(scaled, profile_epoch=epoch)
        snapshot = self.reducer.reduce_all(model_weights=self.optimizer.current_weights_tuple())

        prev_step, prev_weights = self.optimizer.step_index, self.optimizer.current_weights_tuple()
        prev_baseline = self.scorch_gate.baseline_index
        step_res = self.optimizer.apply_step(profile_epoch=epoch, snapshot=snapshot)
        verdict = self.scorch_gate.evaluate_snapshot(snapshot, raw_severity_overrides=raw_severity_overrides)

        counts: dict[tuple[str, str], int] = {}
        for s in ordered:
            counts[(s.drum_id, s.lot_code)] = counts.get((s.drum_id, s.lot_code), 0) + 1
        revisions = [(d, lot, c) for (d, lot), c in sorted(counts.items())]

        try:
            outcome = self.store.commit_checkpoint(
                expected_version=target_ver, profile_epoch=epoch, batch_key=batch_key,
                payload_hash=payload_hash, step_index=step_res.step_index, active_count=snapshot.active_count,
                caramelization_index=snapshot.caramelization_index, weights=step_res.weights_after,
                reduction_digest=snapshot.digest, quarantined_drums=verdict.quarantined_drums,
                drum_revisions=revisions,
            )
        except Exception:
            self.optimizer.reset_to_checkpoint(epoch, prev_step, prev_weights)
            self.scorch_gate.reset_epoch(epoch, restored_baseline=prev_baseline)
            raise

        if outcome.idempotent_replay:
            self.optimizer.reset_to_checkpoint(epoch, prev_step, prev_weights)
            self.scorch_gate.reset_epoch(epoch, restored_baseline=prev_baseline)

        self._staged_samples.clear()
        return {
            "committed": outcome.committed, "idempotent_replay": outcome.idempotent_replay,
            "version": outcome.version, "profile_epoch": outcome.profile_epoch,
            "anchor": anchor.to_dict(), "reduction": snapshot.to_dict(),
            "optimizer_step": step_res.to_dict(), "scorch_verdict": verdict.to_dict(),
            "checkpoint": outcome.record.to_dict(),
        }

    def ingest_batch(
        self,
        batch_key: str,
        points: Sequence[RoastTelemetryPoint],
        expected_version: int | None = None,
        causal_cutoff_ms: int | None = None,
        raw_severity_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Stage and commit a complete batch of drum telemetry in one call."""
        intake_report = self.stage_micro_batch(points, causal_cutoff_ms=causal_cutoff_ms)
        result = self.commit_staged_batch(
            batch_key=batch_key, expected_version=expected_version, raw_severity_overrides=raw_severity_overrides
        )
        result["intake"] = intake_report.to_summary_dict()
        return result

    def retract_drum_lot(self, drum_id: str, lot_code: str = "", reason: str = "thermocouple_drift") -> dict[str, Any]:
        """Retract a drum or lot from active reduction and log it in the ledger."""
        clean_drum, clean_lot = drum_id.strip().upper(), lot_code.strip().upper()
        stale_keys = [
            k for k, s in self._staged_samples.items()
            if s.drum_id == clean_drum and (not clean_lot or s.lot_code == clean_lot)
        ]
        for key in stale_keys:
            del self._staged_samples[key]
        removed = max(len(stale_keys), self.reducer.retract_lot_or_drum(clean_drum, clean_lot or None))
        rec = self.store.record_retraction(self.active_epoch, clean_drum, clean_lot, reason, removed)
        snap = self.reducer.reduce_all(model_weights=self.optimizer.current_weights_tuple())
        return {
            "retraction_id": rec.retraction_id, "profile_epoch": rec.profile_epoch,
            "drum_id": rec.drum_id, "lot_code": rec.lot_code, "retracted_count": removed,
            "updated_reduction": snap.to_dict(),
        }

    def rollback_version(self, target_version: int) -> dict[str, Any]:
        """Atomically roll back ledger and fence scaler, reducer, optimizer, and scorch gate."""
        outcome = self.store.rollback_to_version(target_version)
        new_epoch, restored = outcome.new_profile_epoch, outcome.restored_record
        self._staged_samples.clear()
        self.scaler.reset_epoch(new_epoch)
        self.reducer.reset_epoch(new_epoch)
        self.optimizer.reset_to_checkpoint(new_epoch, restored.step_index, restored.weights)
        self.scorch_gate.reset_epoch(
            new_epoch, restored_baseline=restored.caramelization_index if restored.version > 0 else None
        )
        return {
            "rolled_back_from": outcome.rolled_back_from, "restored_version": outcome.restored_version,
            "new_profile_epoch": new_epoch, "invalidated_revisions": outcome.invalidated_revisions,
            "restored_checkpoint": restored.to_dict(), "optimizer_state": self.optimizer.snapshot_state().to_dict(),
        }

    def get_checkpoint_state(self, version: int | None = None) -> dict[str, Any]:
        """Inspect active ledger state and requested checkpoint record."""
        active_ver, active_epoch = self.store.get_active_state()
        ckpt = self.store.get_checkpoint(active_ver if version is None else int(version))
        return {
            "active_version": active_ver, "active_epoch": active_epoch,
            "checkpoint": ckpt.to_dict(), "optimizer_state": self.optimizer.snapshot_state().to_dict(),
            "quarantined_drums": list(self.scorch_gate.quarantined_drums),
            "total_checkpoints": len(self.store.list_checkpoints()),
            "total_retractions": len(self.store.list_retractions()),
        }

    def close(self) -> None:
        self.store.close()
