"""Contracts for midpoint-anchored roast curve scaling and saturation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScaleConfig:
    """Configuration for high-precision midpoint-anchored feature scaling."""

    epsilon: str = "1e-9"
    saturation_bound: str = "6.0"
    target_caramel_temp_c: str = "205.0"
    crack_reference_window_s: str = "120.0"
    decimal_precision: int = 28


@dataclass(frozen=True)
class CurveScaleAnchor:
    """Shift-invariant scale anchor derived from min-max midpoints."""

    profile_epoch: int
    sample_count: int
    temp_midpoint: str
    temp_mean_offset: str
    temp_half_span: str
    temp_std: str
    airflow_midpoint: str
    airflow_mean_offset: str
    airflow_std: str
    ror_midpoint: str
    ror_mean_offset: str
    ror_std: str
    zero_variance_features: tuple[str, ...]
    is_empty: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize scale anchor state into a JSON-compatible dictionary."""
        return {
            "profile_epoch": self.profile_epoch,
            "sample_count": self.sample_count,
            "temp_midpoint": self.temp_midpoint,
            "temp_mean_offset": self.temp_mean_offset,
            "temp_half_span": self.temp_half_span,
            "temp_std": self.temp_std,
            "airflow_midpoint": self.airflow_midpoint,
            "airflow_mean_offset": self.airflow_mean_offset,
            "airflow_std": self.airflow_std,
            "ror_midpoint": self.ror_midpoint,
            "ror_mean_offset": self.ror_mean_offset,
            "ror_std": self.ror_std,
            "zero_variance_features": list(self.zero_variance_features),
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class ScaledRoastFeature:
    """Normalized, bounded feature vector ready for exact lot reduction."""

    canonical_key: tuple[str, str, int]
    drum_id: str
    lot_code: str
    tick_ms: int
    radix_bucket: int
    temp_z: str
    airflow_z: str
    ror_z: str
    crack_progress: str
    caramel_signal: str
    weight_kg: str
    profile_epoch: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaled feature values into strings for exact reporting."""
        return {
            "drum_id": self.drum_id,
            "lot_code": self.lot_code,
            "tick_ms": self.tick_ms,
            "radix_bucket": self.radix_bucket,
            "temp_z": self.temp_z,
            "airflow_z": self.airflow_z,
            "ror_z": self.ror_z,
            "crack_progress": self.crack_progress,
            "caramel_signal": self.caramel_signal,
            "weight_kg": self.weight_kg,
            "profile_epoch": self.profile_epoch,
        }
