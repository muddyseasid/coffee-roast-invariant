"""End-to-end orchestration pipeline connecting intake, scaling, reduction, optimization, gating, and checkpoints."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from coffee_roast_invariant.bean_lot_reducer import BeanLotReducerService, ReducerConfig
from coffee_roast_invariant.caramel_curve_scale import CaramelCurveScaleService, ScaleConfig
from coffee_roast_invariant.maillard_step_opt import MaillardStepOptService, OptimizerConfig
from coffee_roast_invariant.release_decision import ReleaseDecision, ReleaseDecisionConfig, ReleaseDecisionService
from coffee_roast_invariant.roast_ckpt_store import CheckpointStoreConfig, RoastCkptStoreService
from coffee_roast_invariant.roaster_drum_intake import (
    AcceptedRoastSample,
    IntakeBatchReport,
    IntakePolicy,
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)
from coffee_roast_invariant.scorch_anomaly_gate import ScorchAnomalyGateService, ScorchGateConfig, ScorchGateVerdict
from coffee_roast_invariant.scorch_anomaly_gate.contracts import DrumRiskScore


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
        release_config: ReleaseDecisionConfig | None = None,
    ) -> None:
        self.store = RoastCkptStoreService(CheckpointStoreConfig(db_path=db_path, json_mirror_path=json_mirror_path))
        active_ver, active_epoch = self.store.get_active_state()
        active_ckpt = self.store.get_checkpoint(active_ver)
        self.intake = RoasterDrumIntakeService(intake_policy or IntakePolicy())
        self.scaler = CaramelCurveScaleService(scale_config or ScaleConfig(), active_epoch=active_epoch)
        self.reducer = BeanLotReducerService(reducer_config or ReducerConfig(), active_epoch=active_epoch)
        self.optimizer = MaillardStepOptService(optimizer_config or OptimizerConfig(), active_epoch=active_epoch)
        self.scorch_gate = ScorchAnomalyGateService(scorch_config or ScorchGateConfig(), active_epoch=active_epoch)
        self.release_service = ReleaseDecisionService(release_config or ReleaseDecisionConfig())
        if active_ver > 0:
            self.optimizer.reset_to_checkpoint(active_epoch, active_ckpt.step_index, active_ckpt.weights)
            self.scorch_gate.reset_epoch(active_epoch, restored_baseline=active_ckpt.caramelization_index)
        self._staged_samples: dict[tuple[str, str, int], AcceptedRoastSample] = {}
        # Lot accumulation state: micro-batches sharing a lot_key accumulate in
        # the reducer and scaler until the lot is finalized, so split commits
        # reconcile exactly with one whole-batch commit of the same lot.
        self._active_lot_key: str | None = None
        self._lot_retracted_drums: set[str] = set()
        self._lot_accepted_samples: dict[tuple[str, str, int], AcceptedRoastSample] = {}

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
        lot_key: str | None = None,
        finalize_lot: bool = True,
    ) -> dict[str, Any]:
        """Scale, reduce, gate, adjudicate release, and commit staged samples.

        Alerted roasts are quarantined and re-evaluated on a clean snapshot;
        the formal optimizer is only stepped on clean, finalized lots. When a
        ``lot_key`` is supplied, micro-batches accumulate in the scaler and
        reducer until ``finalize_lot`` is set, making split commits reconcile
        bit-for-bit with a single whole-batch commit of the same telemetry.
        """
        active_ver, epoch = self.store.get_active_state()
        target_ver = active_ver if expected_version is None else int(expected_version)
        ordered_all = sorted(self._staged_samples.values(), key=lambda item: item.canonical_key)
        payload_hash = self.compute_payload_hash(ordered_all)

        # Lot boundary handling: a new lot_key starts fresh accumulation; the
        # default (no lot_key) preserves the historical per-batch reset behavior.
        lot_mode = lot_key is not None
        if lot_mode and self._active_lot_key != lot_key:
            self.scaler.accumulator.reset(epoch)
            self.reducer.reset_epoch(epoch)
            self._active_lot_key = lot_key
            self._lot_retracted_drums.clear()
            self._lot_accepted_samples.clear()

        # Fold this micro-batch into the lot/batch anchor statistics and retain
        # the accepted samples so a finalized lot can re-transform everything
        # against the single final anchor (bounded O(n) memory for the lot).
        self.scaler.accumulator.fold(ordered_all)
        if lot_mode:
            for sample in ordered_all:
                self._lot_accepted_samples[sample.canonical_key] = sample
        if lot_mode and not finalize_lot:
            # Incremental intermediate checkpoint: use a cheap O(batch-size)
            # anchor over only this micro-batch so per-commit cost never scales
            # with the accumulated lot size (overall O(n)). The final commit
            # re-reduces the complete lot against one whole-lot anchor.
            anchor = self.scaler.accumulator.build_partial_anchor(ordered_all)
            self.scaler._cached_anchor = anchor
            return self._commit_intermediate(
                batch_key=batch_key,
                target_ver=target_ver,
                epoch=epoch,
                payload_hash=payload_hash,
                anchor=anchor,
                ordered_all=ordered_all,
                raw_severity_overrides=raw_severity_overrides,
            )

        # Final (or standalone) commit: materialize the whole-lot anchor once and
        # re-transform every retained sample so the result is bit-for-bit
        # identical to one whole-batch transform of the same telemetry.
        anchor = self.scaler.accumulator.build_anchor()
        self.scaler._cached_anchor = anchor

        if lot_mode:
            effective_samples = sorted(
                self._lot_accepted_samples.values(), key=lambda item: item.canonical_key
            )
        else:
            effective_samples = ordered_all

        return self._commit_final(
            batch_key=batch_key,
            target_ver=target_ver,
            epoch=epoch,
            payload_hash=payload_hash,
            anchor=anchor,
            effective_samples=effective_samples,
            raw_severity_overrides=raw_severity_overrides,
            finalize_lot=finalize_lot,
            lot_mode=lot_mode,
        )

    def _preview_isolation(
        self,
        samples: Sequence[AcceptedRoastSample],
        anchor: Any,
        epoch: int,
        raw_severity_overrides: dict[str, float] | None,
    ) -> tuple[Any, Any, set[str]]:
        """Transform/reduce samples and return the freshly isolated drum set."""
        scaled = self.scaler.transform_samples(samples, anchor)
        self.reducer.reset_epoch(epoch)
        self.reducer.stage_features(scaled, profile_epoch=epoch)
        snapshot = self.reducer.reduce_all(model_weights=self.optimizer.current_weights_tuple())
        preview = self.scorch_gate.preview_snapshot(
            snapshot, raw_severity_overrides=raw_severity_overrides
        )
        freshly_flagged = {
            score.drum_id
            for score in preview.drum_scores
            if score.quarantined and not score.reason.startswith("retained:")
        }
        return snapshot, scaled, freshly_flagged

    def _commit_intermediate(
        self,
        batch_key: str,
        target_ver: int,
        epoch: int,
        payload_hash: str,
        anchor: Any,
        ordered_all: Sequence[AcceptedRoastSample],
        raw_severity_overrides: dict[str, float] | None,
    ) -> dict[str, Any]:
        """Persist an incremental, model-neutral micro-batch checkpoint.

        Only this micro-batch's window is scored (via the non-mutating preview);
        no tombstones are written and neither the gate baseline nor any lot-wide
        quarantine state changes, so a small-window outlier cannot poison the
        authoritative whole-lot decision made at finalization.
        """
        # Score only this micro-batch window through the non-mutating preview;
        # no tombstones are written and neither the gate baseline nor any
        # lot-wide quarantine state changes, so a small-window outlier cannot
        # poison the authoritative whole-lot decision made at finalization.
        snapshot, _, window_flagged = self._preview_isolation(
            ordered_all, anchor, epoch, raw_severity_overrides
        )
        verdict = self.scorch_gate.preview_snapshot(
            snapshot, raw_severity_overrides=raw_severity_overrides
        )
        if window_flagged:
            verdict = self._verdict_with_isolated_evidence(
                verdict, list(ordered_all), window_flagged
            )
        step_res = self.optimizer.noop_step(profile_epoch=epoch)
        release = self.release_service.adjudicate(verdict, total_samples=len(ordered_all))
        revisions = self._revisions_for(list(ordered_all))

        prev_step, prev_weights = self.optimizer.step_index, self.optimizer.current_weights_tuple()
        prev_baseline = self.scorch_gate.baseline_index
        try:
            outcome = self.store.commit_checkpoint(
                expected_version=target_ver, profile_epoch=epoch, batch_key=batch_key,
                payload_hash=payload_hash, step_index=step_res.step_index, active_count=snapshot.active_count,
                caramelization_index=snapshot.caramelization_index, weights=step_res.weights_after,
                reduction_digest=snapshot.digest, quarantined_drums=verdict.quarantined_drums,
                drum_revisions=revisions, model_applied=False, drift_alert=verdict.drift_alert,
                release_decision=release.decision, release_confidence=release.confidence,
                release_rationale=release.rationale,
            )
        except Exception:
            self.optimizer.reset_to_checkpoint(epoch, prev_step, prev_weights)
            self.scorch_gate.reset_epoch(epoch, restored_baseline=prev_baseline)
            raise

        if outcome.idempotent_replay:
            self.optimizer.reset_to_checkpoint(epoch, prev_step, prev_weights)
            self.scorch_gate.reset_epoch(epoch, restored_baseline=prev_baseline)
            release = self._release_from_record(outcome.record, verdict)

        self._staged_samples.clear()
        return {
            "committed": outcome.committed, "idempotent_replay": outcome.idempotent_replay,
            "version": outcome.version, "profile_epoch": outcome.profile_epoch,
            "model_applied": outcome.record.model_applied,
            "lot_key": self._active_lot_key, "finalize_lot": False,
            "isolated_drums": list(sorted(window_flagged)),
            "anchor": anchor.to_dict(), "reduction": snapshot.to_dict(),
            "optimizer_step": step_res.to_dict(), "scorch_verdict": verdict.to_dict(),
            "release_decision": release.to_dict(),
            "checkpoint": outcome.record.to_dict(),
        }

    def _commit_final(
        self,
        batch_key: str,
        target_ver: int,
        epoch: int,
        payload_hash: str,
        anchor: Any,
        effective_samples: Sequence[AcceptedRoastSample],
        raw_severity_overrides: dict[str, float] | None,
        finalize_lot: bool,
        lot_mode: bool,
    ) -> dict[str, Any]:
        """Run the authoritative whole-lot reduction, gating, step, and commit."""
        candidate_snapshot, _, isolated_set = self._preview_isolation(
            list(effective_samples), anchor, epoch, raw_severity_overrides
        )
        new_isolated = tuple(
            sorted(d for d in isolated_set if d not in self._lot_retracted_drums)
        )
        prev_step, prev_weights = self.optimizer.step_index, self.optimizer.current_weights_tuple()
        prev_baseline = self.scorch_gate.baseline_index

        clean_samples = [s for s in effective_samples if s.drum_id not in isolated_set]
        if isolated_set:
            for drum_id in new_isolated:
                self.reducer.retract_lot_or_drum(drum_id=drum_id)
                self._lot_retracted_drums.add(drum_id)
            clean_scaled = self.scaler.transform_samples(clean_samples, anchor)
            self.reducer.reset_epoch(epoch)
            self.reducer.stage_features(clean_scaled, profile_epoch=epoch)
            snapshot = self.reducer.reduce_all(model_weights=self.optimizer.current_weights_tuple())
            verdict = self.scorch_gate.evaluate_snapshot(
                snapshot, raw_severity_overrides=raw_severity_overrides
            )
            verdict = self._with_quarantine(
                verdict, tuple(sorted(set(verdict.quarantined_drums) | isolated_set))
            )
        else:
            snapshot = candidate_snapshot
            verdict = self.scorch_gate.evaluate_snapshot(
                snapshot, raw_severity_overrides=raw_severity_overrides
            )

        alert_blocks_model = bool(isolated_set) or verdict.drift_alert
        model_applied = finalize_lot and not alert_blocks_model
        if model_applied:
            step_res = self.optimizer.apply_step(profile_epoch=epoch, snapshot=snapshot)
        else:
            step_res = self.optimizer.noop_step(profile_epoch=epoch)

        if isolated_set:
            verdict = self._verdict_with_isolated_evidence(
                verdict, list(effective_samples), isolated_set
            )
        release = self.release_service.adjudicate(
            verdict, total_samples=len(effective_samples)
        )
        revisions = self._revisions_for(clean_samples)

        try:
            outcome = self.store.commit_checkpoint(
                expected_version=target_ver, profile_epoch=epoch, batch_key=batch_key,
                payload_hash=payload_hash, step_index=step_res.step_index, active_count=snapshot.active_count,
                caramelization_index=snapshot.caramelization_index, weights=step_res.weights_after,
                reduction_digest=snapshot.digest, quarantined_drums=verdict.quarantined_drums,
                drum_revisions=revisions, model_applied=model_applied, drift_alert=verdict.drift_alert,
                release_decision=release.decision, release_confidence=release.confidence,
                release_rationale=release.rationale,
            )
        except Exception:
            self.optimizer.reset_to_checkpoint(epoch, prev_step, prev_weights)
            self.scorch_gate.reset_epoch(epoch, restored_baseline=prev_baseline)
            raise

        if outcome.idempotent_replay:
            self.optimizer.reset_to_checkpoint(epoch, prev_step, prev_weights)
            self.scorch_gate.reset_epoch(epoch, restored_baseline=prev_baseline)
            release = self._release_from_record(outcome.record, verdict)

        if finalize_lot and lot_mode and not outcome.idempotent_replay:
            self._active_lot_key = None
            self._lot_retracted_drums.clear()
            self._lot_accepted_samples.clear()

        self._staged_samples.clear()
        return {
            "committed": outcome.committed, "idempotent_replay": outcome.idempotent_replay,
            "version": outcome.version, "profile_epoch": outcome.profile_epoch,
            "model_applied": outcome.record.model_applied,
            "lot_key": self._active_lot_key if lot_mode else None, "finalize_lot": bool(finalize_lot),
            "isolated_drums": list(sorted(isolated_set)),
            "anchor": anchor.to_dict(), "reduction": snapshot.to_dict(),
            "optimizer_step": step_res.to_dict(), "scorch_verdict": verdict.to_dict(),
            "release_decision": release.to_dict(),
            "checkpoint": outcome.record.to_dict(),
        }

    @staticmethod
    def _revisions_for(clean_samples: Sequence[AcceptedRoastSample]) -> list[tuple[str, str, int]]:
        """Build canonical drum/lot revision counts from clean samples."""
        counts: dict[tuple[str, str], int] = {}
        for sample in clean_samples:
            key = (sample.drum_id, sample.lot_code)
            counts[key] = counts.get(key, 0) + 1
        return [(drum, lot, count) for (drum, lot), count in sorted(counts.items())]

    def _verdict_with_isolated_evidence(
        self,
        clean_verdict: ScorchGateVerdict,
        effective_samples: Sequence[AcceptedRoastSample],
        isolated_set: set[str],
    ) -> ScorchGateVerdict:
        """Attach isolated-drum evidence so the adjudicator sees the full lot."""
        present = {score.drum_id for score in clean_verdict.drum_scores}
        extra: list[DrumRiskScore] = []
        for drum_id in sorted(isolated_set):
            if drum_id in present:
                continue
            sample_count = sum(1 for s in effective_samples if s.drum_id == drum_id)
            extra.append(
                DrumRiskScore(
                    drum_id=drum_id,
                    sample_count=sample_count,
                    caramel_score=clean_verdict.batch_caramel_index,
                    deviation_from_median=clean_verdict.drift_delta,
                    normalized_risk_weight="0.000000000000",
                    quarantined=True,
                    reason="excluded_scorch_isolation",
                )
            )
        if not extra:
            return clean_verdict
        return ScorchGateVerdict(
            profile_epoch=clean_verdict.profile_epoch,
            batch_caramel_index=clean_verdict.batch_caramel_index,
            baseline_caramel_index=clean_verdict.baseline_caramel_index,
            drift_delta=clean_verdict.drift_delta,
            drift_alert=clean_verdict.drift_alert,
            quarantined_drums=clean_verdict.quarantined_drums,
            drum_scores=tuple(clean_verdict.drum_scores) + tuple(extra),
            weight_sum_check=clean_verdict.weight_sum_check,
        )

    @staticmethod
    def _with_quarantine(verdict: ScorchGateVerdict, quarantined: tuple[str, ...]) -> ScorchGateVerdict:
        """Return a copy of a gate verdict with an explicit quarantine set."""
        return ScorchGateVerdict(
            profile_epoch=verdict.profile_epoch,
            batch_caramel_index=verdict.batch_caramel_index,
            baseline_caramel_index=verdict.baseline_caramel_index,
            drift_delta=verdict.drift_delta,
            drift_alert=verdict.drift_alert,
            quarantined_drums=tuple(sorted(quarantined)),
            drum_scores=verdict.drum_scores,
            weight_sum_check=verdict.weight_sum_check,
        )

    @staticmethod
    def _release_from_record(record: Any, fallback_verdict: ScorchGateVerdict) -> ReleaseDecision:
        """Reconstruct the persisted adjudication when replaying an idempotent batch."""
        if record.release_decision:
            return ReleaseDecision(
                decision=record.release_decision,
                confidence=record.release_confidence,
                total_samples=record.active_count,
                drum_count=len(fallback_verdict.drum_scores),
                quarantined_drums=tuple(record.quarantined_drums),
                quarantined_sample_count=0,
                quarantined_sample_fraction="0.000000000000",
                quarantined_risk_fraction="0.000000000000",
                mean_quarantined_risk_weight="0.000000000000",
                rationale_codes=("IDEMPOTENT_REPLAY",),
                rationale=record.release_rationale,
            )
        return ReleaseDecisionService().adjudicate(fallback_verdict, total_samples=record.active_count)

    def ingest_batch(
        self,
        batch_key: str,
        points: Sequence[RoastTelemetryPoint],
        expected_version: int | None = None,
        causal_cutoff_ms: int | None = None,
        raw_severity_overrides: dict[str, float] | None = None,
        lot_key: str | None = None,
        finalize_lot: bool = True,
    ) -> dict[str, Any]:
        """Stage and commit a complete batch of drum telemetry in one call."""
        intake_report = self.stage_micro_batch(points, causal_cutoff_ms=causal_cutoff_ms)
        result = self.commit_staged_batch(
            batch_key=batch_key, expected_version=expected_version,
            raw_severity_overrides=raw_severity_overrides,
            lot_key=lot_key, finalize_lot=finalize_lot,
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
        self._active_lot_key = None
        self._lot_retracted_drums.clear()
        self._lot_accepted_samples.clear()
        self.scaler.reset_epoch(new_epoch)
        self.reducer.reset_epoch(new_epoch)
        self.optimizer.reset_to_checkpoint(new_epoch, restored.step_index, restored.weights)
        self.scorch_gate.reset_epoch(
            new_epoch, restored_baseline=restored.caramelization_index if restored.version > 0 else None
        )
        # Re-arm the quarantines that were active at the restored release point
        # so the rollback reinstates the original release/hold posture rather
        # than silently clearing an in-force scorch quarantine.
        for drum_id in restored.quarantined_drums:
            self.scorch_gate.retain_quarantine(drum_id, reason="restored_from_checkpoint")
        return {
            "rolled_back_from": outcome.rolled_back_from, "restored_version": outcome.restored_version,
            "new_profile_epoch": new_epoch, "invalidated_revisions": outcome.invalidated_revisions,
            "restored_checkpoint": restored.to_dict(),
            "restored_release": {
                "decision": restored.release_decision,
                "confidence": restored.release_confidence,
                "rationale": restored.release_rationale,
                "model_applied": restored.model_applied,
                "quarantined_drums": list(restored.quarantined_drums),
            },
            "optimizer_state": self.optimizer.snapshot_state().to_dict(),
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
