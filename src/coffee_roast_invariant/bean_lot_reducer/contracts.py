"""Contracts for radix-bucketed exact Decimal reduction of coffee roast lots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReducerConfig:
    """Configuration for radix-bucketed high-precision lot reduction."""

    radix_buckets: int = 8
    decimal_precision: int = 28
    quantize_places: str = "0.000000000001"
    default_weights: tuple[str, str, str, str] = ("0.45", "-0.15", "0.25", "0.15")


@dataclass(frozen=True)
class RadixShardAggregate:
    """Partial sufficient statistics reduced from a single canonical radix bucket."""

    radix_bucket: int
    profile_epoch: int
    sample_count: int
    weight_sum: str
    caramel_weighted_sum: str
    temp_z_sum: str
    airflow_z_sum: str
    ror_z_sum: str
    crack_sum: str
    grad_sums: tuple[str, str, str, str]
    per_drum_caramel_sums: dict[str, str]
    per_drum_weight_sums: dict[str, str]
    per_drum_counts: dict[str, int]
    canonical_keys: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class LotReductionSnapshot:
    """Order- and batch-invariant reduction snapshot across all active drums."""

    profile_epoch: int
    active_count: int
    retracted_count: int
    weight_total: str
    caramelization_index: str
    mean_temp_z: str
    mean_airflow_z: str
    mean_ror_z: str
    mean_crack_progress: str
    grad_vector: tuple[str, str, str, str]
    grad_sums: tuple[str, str, str, str]
    per_drum_caramel: dict[str, str]
    per_drum_counts: dict[str, int]
    radix_merges: int
    digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot into JSON-compatible representation."""
        return {
            "profile_epoch": self.profile_epoch,
            "active_count": self.active_count,
            "retracted_count": self.retracted_count,
            "weight_total": self.weight_total,
            "caramelization_index": self.caramelization_index,
            "mean_temp_z": self.mean_temp_z,
            "mean_airflow_z": self.mean_airflow_z,
            "mean_ror_z": self.mean_ror_z,
            "mean_crack_progress": self.mean_crack_progress,
            "grad_vector": list(self.grad_vector),
            "per_drum_caramel": dict(self.per_drum_caramel),
            "per_drum_counts": dict(self.per_drum_counts),
            "radix_merges": self.radix_merges,
            "digest": self.digest,
        }
