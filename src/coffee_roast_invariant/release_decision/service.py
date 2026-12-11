"""Sample-size-aware release adjudication service.

This service is deliberately isolated from the production optimizer: it only
reads the scorch gate's verdict and the reduction snapshot. Alerted roasts are
adjudicated here and never mutate the formal model weights.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from coffee_roast_invariant.release_decision.contracts import (
    DrumReleaseEvidence,
    ReleaseDecision,
    ReleaseDecisionConfig,
)
from coffee_roast_invariant.scorch_anomaly_gate.contracts import ScorchGateVerdict

_DECISION_RELEASE = "RELEASE"
_DECISION_HOLD = "HOLD"
_CONFIDENCE_LOW = "low"
_CONFIDENCE_MEDIUM = "medium"
_CONFIDENCE_HIGH = "high"


class ReleaseDecisionService:
    """Adjudicates release versus whole-lot hold and writes the rationale."""

    def __init__(self, config: ReleaseDecisionConfig | None = None) -> None:
        self._config = config or ReleaseDecisionConfig()

    @property
    def config(self) -> ReleaseDecisionConfig:
        """Return the active adjudication thresholds."""
        return self._config

    def _quantize(self, value: Decimal) -> str:
        quantum = Decimal(self._config.quantize_places)
        q_val = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
        if q_val == Decimal("0"):
            q_val = Decimal("0").quantize(quantum)
        return format(q_val, "f")

    def adjudicate(
        self,
        verdict: ScorchGateVerdict,
        total_samples: int,
    ) -> ReleaseDecision:
        """Decide RELEASE or HOLD from the gate verdict and sample coverage."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            cfg = self._config
            drum_scores = verdict.drum_scores
            drum_count = len(drum_scores)
            quarantined_set = set(verdict.quarantined_drums)

            evidence: list[DrumReleaseEvidence] = []
            quarantined_samples = 0
            quarantined_risk = Decimal("0")
            quarantined_drums: list[str] = []
            for score in drum_scores:
                is_q = score.quarantined or score.drum_id in quarantined_set
                evidence.append(
                    DrumReleaseEvidence(
                        drum_id=score.drum_id,
                        sample_count=score.sample_count,
                        quarantined=is_q,
                        quarantine_reason=score.reason,
                        normalized_risk_weight=score.normalized_risk_weight,
                    )
                )
                if is_q:
                    quarantined_drums.append(score.drum_id)
                    quarantined_samples += int(score.sample_count)
                    quarantined_risk += Decimal(score.normalized_risk_weight)

            total_samples_dec = Decimal(max(1, int(total_samples)))
            sample_fraction = Decimal(quarantined_samples) / total_samples_dec
            if drum_count > 0:
                risk_fraction = quarantined_risk / Decimal(drum_count)
            else:
                risk_fraction = Decimal("0")
            if quarantined_drums:
                mean_risk = quarantined_risk / Decimal(len(quarantined_drums))
            else:
                mean_risk = Decimal("0")

            rationale_codes: list[str] = []
            under_powered = int(total_samples) < int(cfg.min_release_samples)
            too_many_quarantined = len(quarantined_drums) > int(cfg.max_hold_quarantined_drums)
            risk_fraction_breach = risk_fraction > Decimal(cfg.max_hold_risk_fraction)
            mean_risk_breach = mean_risk > Decimal(cfg.max_hold_mean_risk_weight)

            if under_powered:
                rationale_codes.append("INSUFFICIENT_SAMPLES")
            if too_many_quarantined:
                rationale_codes.append("QUARANTINED_DRUM_PRESENT")
            if risk_fraction_breach:
                rationale_codes.append("QUARANTINED_RISK_SHARE_HIGH")
            if mean_risk_breach:
                rationale_codes.append("MEAN_QUARANTINED_RISK_HIGH")

            hold = under_powered or too_many_quarantined or risk_fraction_breach or mean_risk_breach
            decision = _DECISION_HOLD if hold else _DECISION_RELEASE

            if not hold:
                rationale_codes.append("CLEAN_ENOUGH_EVIDENCE")
            if int(total_samples) >= int(cfg.confident_sample_size):
                confidence = _CONFIDENCE_HIGH
            elif int(total_samples) >= int(cfg.min_release_samples):
                confidence = _CONFIDENCE_MEDIUM
            else:
                confidence = _CONFIDENCE_LOW

            rationale = self._compose_rationale(
                decision=decision,
                confidence=confidence,
                total_samples=int(total_samples),
                min_release=int(cfg.min_release_samples),
                quarantined_drums=tuple(sorted(quarantined_drums)),
                under_powered=under_powered,
                risk_fraction_breach=risk_fraction_breach,
                mean_risk_breach=mean_risk_breach,
            )

            return ReleaseDecision(
                decision=decision,
                confidence=confidence,
                total_samples=int(total_samples),
                drum_count=drum_count,
                quarantined_drums=tuple(sorted(quarantined_drums)),
                quarantined_sample_count=quarantined_samples,
                quarantined_sample_fraction=self._quantize(sample_fraction),
                quarantined_risk_fraction=self._quantize(risk_fraction),
                mean_quarantined_risk_weight=self._quantize(mean_risk),
                rationale_codes=tuple(rationale_codes),
                rationale=rationale,
                evidence=tuple(evidence),
            )

    @staticmethod
    def _compose_rationale(
        decision: str,
        confidence: str,
        total_samples: int,
        min_release: int,
        quarantined_drums: tuple[str, ...],
        under_powered: bool,
        risk_fraction_breach: bool,
        mean_risk_breach: bool,
    ) -> str:
        """Write a human-readable basis for the adjudication into the receipt."""
        if decision == _DECISION_RELEASE:
            return (
                f"RELEASE: no drum breached quarantine limits and {total_samples} samples "
                f"meet the minimum release threshold of {min_release}; confidence={confidence}."
            )
        reasons: list[str] = []
        if under_powered:
            reasons.append(
                f"only {total_samples} samples (< minimum {min_release}) so the estimate is under-powered"
            )
        if quarantined_drums:
            reasons.append(f"quarantined drums present: {', '.join(quarantined_drums)}")
        if risk_fraction_breach:
            reasons.append("quarantined drums hold an excessive share of normalized risk weight")
        if mean_risk_breach:
            reasons.append("mean risk weight of quarantined drums exceeds the hold limit")
        return "HOLD: " + "; ".join(reasons) + f"; confidence={confidence}."
