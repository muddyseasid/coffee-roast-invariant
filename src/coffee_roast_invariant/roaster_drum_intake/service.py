"""Deterministic telemetry intake, causal filtering, and radix bucketing."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from coffee_roast_invariant.roaster_drum_intake.contracts import (
    AcceptedRoastSample,
    IntakeBatchReport,
    IntakePolicy,
    RoastTelemetryPoint,
)


class RoasterDrumIntakeService:
    """Sanitizes multi-drum roast telemetry and assigns canonical radix buckets."""

    def __init__(self, default_policy: IntakePolicy | None = None) -> None:
        self._default_policy = default_policy or IntakePolicy()

    @property
    def default_policy(self) -> IntakePolicy:
        """Return the configured default intake policy."""
        return self._default_policy

    @staticmethod
    def canonicalize_key(drum_id: str, lot_code: str, tick_ms: int) -> tuple[str, str, int]:
        """Normalize drum and lot identifiers into a canonical sorting key."""
        clean_drum = drum_id.strip().upper()
        clean_lot = lot_code.strip().upper()
        if not clean_drum or not clean_lot:
            raise ValueError("drum_id and lot_code must be non-empty strings")
        return (clean_drum, clean_lot, int(tick_ms))

    @staticmethod
    def compute_radix_bucket(
        drum_id: str,
        lot_code: str,
        tick_ms: int,
        radix: int,
    ) -> int:
        """Map a canonical sample key into a deterministic shard bucket."""
        if radix < 1:
            raise ValueError("shard_radix must be at least 1")
        token = f"{drum_id}|{lot_code}|{tick_ms}".encode("utf-8")
        digest = hashlib.sha256(token).digest()
        bucket_int = int.from_bytes(digest[:8], byteorder="big", signed=False)
        return bucket_int % radix

    @staticmethod
    def _all_numeric_finite(point: RoastTelemetryPoint) -> bool:
        """Verify that every telemetry measurement is a finite number."""
        values = (
            point.bean_temp_c,
            point.exhaust_airflow_cfm,
            point.rate_of_rise_cpm,
            point.first_crack_offset_s,
            point.batch_weight_kg,
        )
        return all(math.isfinite(val) for val in values)

    @staticmethod
    def _within_physical_bounds(
        point: RoastTelemetryPoint,
        policy: IntakePolicy,
    ) -> bool:
        """Check whether sensor readings fall within allowed operating envelopes."""
        if point.tick_ms < 0:
            return False
        if point.batch_weight_kg <= 0.0:
            return False
        if policy.enforce_temp_bounds:
            if not (policy.min_temp_c <= point.bean_temp_c <= policy.max_temp_c):
                return False
        if not (policy.min_airflow_cfm <= point.exhaust_airflow_cfm <= policy.max_airflow_cfm):
            return False
        if abs(point.rate_of_rise_cpm) > policy.max_abs_ror_cpm:
            return False
        return True

    @staticmethod
    def _candidate_tiebreak_tuple(sample: AcceptedRoastSample) -> tuple[object, ...]:
        """Provide an order-independent tie-breaker for duplicate canonical keys."""
        return (
            sample.canonical_key,
            round(sample.bean_temp_c, 9),
            round(sample.exhaust_airflow_cfm, 9),
            round(sample.rate_of_rise_cpm, 9),
            round(sample.first_crack_offset_s, 9),
            round(sample.batch_weight_kg, 9),
        )

    def ingest_points(
        self,
        points: Sequence[RoastTelemetryPoint],
        policy: IntakePolicy | None = None,
        profile_epoch: int = 1,
    ) -> IntakeBatchReport:
        """Filter, validate, deduplicate, sort, and bucket raw drum telemetry."""
        active_policy = policy or self._default_policy
        if active_policy.shard_radix < 1:
            raise ValueError("shard_radix must be at least 1")

        dropped_padding = 0
        dropped_idle = 0
        dropped_non_finite = 0
        dropped_future_causal = 0
        dropped_out_of_range = 0
        candidates: list[AcceptedRoastSample] = []

        for point in points:
            if point.is_padding:
                dropped_padding += 1
                continue
            if point.drum_idle:
                dropped_idle += 1
                continue
            if not self._all_numeric_finite(point):
                dropped_non_finite += 1
                continue
            if (
                active_policy.reject_future_ticks
                and active_policy.causal_cutoff_ms is not None
                and point.tick_ms > active_policy.causal_cutoff_ms
            ):
                dropped_future_causal += 1
                continue
            if not self._within_physical_bounds(point, active_policy):
                dropped_out_of_range += 1
                continue

            try:
                key = self.canonicalize_key(point.drum_id, point.lot_code, point.tick_ms)
            except ValueError:
                dropped_out_of_range += 1
                continue

            drum_id, lot_code, tick_ms = key
            bucket = self.compute_radix_bucket(
                drum_id=drum_id,
                lot_code=lot_code,
                tick_ms=tick_ms,
                radix=active_policy.shard_radix,
            )
            candidates.append(
                AcceptedRoastSample(
                    canonical_key=key,
                    drum_id=drum_id,
                    lot_code=lot_code,
                    tick_ms=tick_ms,
                    radix_bucket=bucket,
                    bean_temp_c=float(point.bean_temp_c),
                    exhaust_airflow_cfm=float(point.exhaust_airflow_cfm),
                    rate_of_rise_cpm=float(point.rate_of_rise_cpm),
                    first_crack_offset_s=float(point.first_crack_offset_s),
                    batch_weight_kg=float(point.batch_weight_kg),
                    profile_epoch=int(profile_epoch),
                )
            )

        candidates.sort(key=self._candidate_tiebreak_tuple)
        deduped: list[AcceptedRoastSample] = []
        seen_keys: set[tuple[str, str, int]] = set()
        dropped_duplicate_keys = 0

        for sample in candidates:
            if sample.canonical_key in seen_keys:
                dropped_duplicate_keys += 1
                continue
            seen_keys.add(sample.canonical_key)
            deduped.append(sample)

        deduped.sort(key=lambda item: item.canonical_key)
        bucket_counts: dict[int, int] = {
            idx: 0 for idx in range(active_policy.shard_radix)
        }
        for sample in deduped:
            bucket_counts[sample.radix_bucket] = bucket_counts.get(sample.radix_bucket, 0) + 1

        return IntakeBatchReport(
            accepted=tuple(deduped),
            dropped_padding=dropped_padding,
            dropped_idle=dropped_idle,
            dropped_non_finite=dropped_non_finite,
            dropped_future_causal=dropped_future_causal,
            dropped_out_of_range=dropped_out_of_range,
            dropped_duplicate_keys=dropped_duplicate_keys,
            radix_bucket_counts=bucket_counts,
            profile_epoch=int(profile_epoch),
        )

    @staticmethod
    def partition_by_radix(
        samples: Sequence[AcceptedRoastSample],
    ) -> dict[int, tuple[AcceptedRoastSample, ...]]:
        """Group validated samples by radix bucket in canonical key order."""
        grouped: dict[int, list[AcceptedRoastSample]] = {}
        for sample in samples:
            grouped.setdefault(sample.radix_bucket, []).append(sample)
        result: dict[int, tuple[AcceptedRoastSample, ...]] = {}
        for bucket_id in sorted(grouped):
            items = sorted(grouped[bucket_id], key=lambda item: item.canonical_key)
            result[bucket_id] = tuple(items)
        return result

    @staticmethod
    def filter_causal_window(
        samples: Sequence[AcceptedRoastSample],
        cutoff_ms: int,
    ) -> tuple[AcceptedRoastSample, ...]:
        """Return only samples at or prior to the causal timestamp cutoff."""
        filtered = [item for item in samples if item.tick_ms <= cutoff_ms]
        filtered.sort(key=lambda item: item.canonical_key)
        return tuple(filtered)
