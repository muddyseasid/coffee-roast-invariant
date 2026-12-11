"""Contracts for sample-size-aware roast lot release adjudication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReleaseDecisionConfig:
    """Thresholds governing release-versus-hold adjudication.

    A lot is released only when its evidence is both clean enough and based
    on enough samples. Tiny but clean lots are held (not silently released)
    and flagged as under-powered so a reviewer can supply more samples.
    """

    min_release_samples: int = 8
    confident_sample_size: int = 24
    max_hold_quarantined_drums: int = 0
    max_hold_risk_fraction: str = "0.25"
    max_hold_mean_risk_weight: str = "0.40"
    decimal_precision: int = 28
    quantize_places: str = "0.000000000001"


@dataclass(frozen=True)
class DrumReleaseEvidence:
    """Per-drum evidence considered by the release adjudicator."""

    drum_id: str
    sample_count: int
    quarantined: bool
    quarantine_reason: str
    normalized_risk_weight: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-drum release evidence into JSON-compatible form."""
        return {
            "drum_id": self.drum_id,
            "sample_count": self.sample_count,
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
            "normalized_risk_weight": self.normalized_risk_weight,
        }


@dataclass(frozen=True)
class ReleaseDecision:
    """System adjudication of whether a roast lot may be released or is held."""

    decision: str
    confidence: str
    total_samples: int
    drum_count: int
    quarantined_drums: tuple[str, ...]
    quarantined_sample_count: int
    quarantined_sample_fraction: str
    quarantined_risk_fraction: str
    mean_quarantined_risk_weight: str
    rationale_codes: tuple[str, ...]
    rationale: str
    evidence: tuple[DrumReleaseEvidence, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        """Serialize the adjudication, including the explicit written basis."""
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "total_samples": self.total_samples,
            "drum_count": self.drum_count,
            "quarantined_drums": list(self.quarantined_drums),
            "quarantined_sample_count": self.quarantined_sample_count,
            "quarantined_sample_fraction": self.quarantined_sample_fraction,
            "quarantined_risk_fraction": self.quarantined_risk_fraction,
            "mean_quarantined_risk_weight": self.mean_quarantined_risk_weight,
            "rationale_codes": list(self.rationale_codes),
            "rationale": self.rationale,
            "evidence": [item.to_dict() for item in self.evidence],
        }
