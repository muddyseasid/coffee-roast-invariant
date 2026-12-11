"""Contracts for scorched-bean drift monitoring and drum quarantine gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScorchGateConfig:
    """Thresholds and weighting parameters for roast scorch detection."""

    drift_z_threshold: str = "2.5"
    quarantine_score_limit: str = "2.2"
    extreme_temp_z_cap: str = "4.0"
    ema_alpha: str = "0.25"
    min_drums_for_quarantine: int = 2
    decimal_precision: int = 28
    quantize_places: str = "0.000000000001"


@dataclass(frozen=True)
class DrumRiskScore:
    """Per-drum anomaly risk and quarantine status within a roast batch."""

    drum_id: str
    sample_count: int
    caramel_score: str
    deviation_from_median: str
    normalized_risk_weight: str
    quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize drum risk diagnostics into a JSON-compatible dictionary."""
        return {
            "drum_id": self.drum_id,
            "sample_count": self.sample_count,
            "caramel_score": self.caramel_score,
            "deviation_from_median": self.deviation_from_median,
            "normalized_risk_weight": self.normalized_risk_weight,
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ScorchGateVerdict:
    """Batch-level scorch drift alert and drum quarantine verdict."""

    profile_epoch: int
    batch_caramel_index: str
    baseline_caramel_index: str
    drift_delta: str
    drift_alert: bool
    quarantined_drums: tuple[str, ...]
    drum_scores: tuple[DrumRiskScore, ...]
    weight_sum_check: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize scorch gate verdict into JSON-compatible representation."""
        return {
            "profile_epoch": self.profile_epoch,
            "batch_caramel_index": self.batch_caramel_index,
            "baseline_caramel_index": self.baseline_caramel_index,
            "drift_delta": self.drift_delta,
            "drift_alert": self.drift_alert,
            "quarantined_drums": list(self.quarantined_drums),
            "drum_scores": [item.to_dict() for item in self.drum_scores],
            "weight_sum_check": self.weight_sum_check,
        }
