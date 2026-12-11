"""Typed contracts for hot-air coffee roaster drum telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RoastTelemetryPoint:
    """Single probe reading emitted by a hot-air coffee roasting drum."""

    drum_id: str
    lot_code: str
    tick_ms: int
    bean_temp_c: float
    exhaust_airflow_cfm: float
    rate_of_rise_cpm: float
    first_crack_offset_s: float
    batch_weight_kg: float = 15.0
    is_padding: bool = False
    drum_idle: bool = False
    profile_epoch: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RoastTelemetryPoint:
        """Deserialize a raw dictionary payload into a telemetry reading."""
        return cls(
            drum_id=str(raw["drum_id"]),
            lot_code=str(raw["lot_code"]),
            tick_ms=int(raw["tick_ms"]),
            bean_temp_c=float(raw["bean_temp_c"]),
            exhaust_airflow_cfm=float(raw["exhaust_airflow_cfm"]),
            rate_of_rise_cpm=float(raw["rate_of_rise_cpm"]),
            first_crack_offset_s=float(raw["first_crack_offset_s"]),
            batch_weight_kg=float(raw.get("batch_weight_kg", 15.0)),
            is_padding=bool(raw.get("is_padding", False)),
            drum_idle=bool(raw.get("drum_idle", False)),
            profile_epoch=int(raw.get("profile_epoch", 1)),
        )


@dataclass(frozen=True)
class IntakePolicy:
    """Validation, causal cutoff, and sharding policy for drum telemetry."""

    causal_cutoff_ms: int | None = None
    shard_radix: int = 8
    min_temp_c: float = 20.0
    max_temp_c: float = 290.0
    enforce_temp_bounds: bool = True
    min_airflow_cfm: float = 0.0
    max_airflow_cfm: float = 1200.0
    max_abs_ror_cpm: float = 60.0
    reject_future_ticks: bool = True


@dataclass(frozen=True)
class AcceptedRoastSample:
    """Validated and canonically keyed roast telemetry sample."""

    canonical_key: tuple[str, str, int]
    drum_id: str
    lot_code: str
    tick_ms: int
    radix_bucket: int
    bean_temp_c: float
    exhaust_airflow_cfm: float
    rate_of_rise_cpm: float
    first_crack_offset_s: float
    batch_weight_kg: float
    profile_epoch: int

    def to_dict(self) -> dict[str, Any]:
        """Convert validated sample into a JSON-serializable mapping."""
        return {
            "drum_id": self.drum_id,
            "lot_code": self.lot_code,
            "tick_ms": self.tick_ms,
            "radix_bucket": self.radix_bucket,
            "bean_temp_c": self.bean_temp_c,
            "exhaust_airflow_cfm": self.exhaust_airflow_cfm,
            "rate_of_rise_cpm": self.rate_of_rise_cpm,
            "first_crack_offset_s": self.first_crack_offset_s,
            "batch_weight_kg": self.batch_weight_kg,
            "profile_epoch": self.profile_epoch,
        }


@dataclass(frozen=True)
class IntakeBatchReport:
    """Summary of accepted samples and rejection counts for an intake pass."""

    accepted: tuple[AcceptedRoastSample, ...]
    dropped_padding: int
    dropped_idle: int
    dropped_non_finite: int
    dropped_future_causal: int
    dropped_out_of_range: int
    dropped_duplicate_keys: int
    radix_bucket_counts: dict[int, int]
    profile_epoch: int

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact counters without duplicating full sample payloads."""
        return {
            "accepted_count": len(self.accepted),
            "dropped_padding": self.dropped_padding,
            "dropped_idle": self.dropped_idle,
            "dropped_non_finite": self.dropped_non_finite,
            "dropped_future_causal": self.dropped_future_causal,
            "dropped_out_of_range": self.dropped_out_of_range,
            "dropped_duplicate_keys": self.dropped_duplicate_keys,
            "radix_bucket_counts": dict(self.radix_bucket_counts),
            "profile_epoch": self.profile_epoch,
        }
