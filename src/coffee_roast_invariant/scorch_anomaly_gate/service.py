"""Cross-batch scorch drift gate with overflow-safe risk weighting and fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from coffee_roast_invariant.bean_lot_reducer.contracts import LotReductionSnapshot
from coffee_roast_invariant.scorch_anomaly_gate.contracts import (
    DrumRiskScore,
    ScorchGateConfig,
    ScorchGateVerdict,
)


class ScorchAnomalyGateService:
    """Monitors caramelization drift and quarantines overheated or faulty drums."""

    def __init__(self, config: ScorchGateConfig | None = None, active_epoch: int = 1) -> None:
        self._config = config or ScorchGateConfig()
        self._active_epoch = int(active_epoch)
        self._baseline_index: Decimal | None = None
        self._observations: int = 0
        self._quarantined_drums: dict[str, str] = {}

    @property
    def active_epoch(self) -> int:
        """Return currently fenced profile epoch."""
        return self._active_epoch

    @property
    def baseline_index(self) -> str | None:
        """Return current EMA baseline caramelization index if initialized."""
        if self._baseline_index is None:
            return None
        return self._quantize(self._baseline_index)

    @property
    def quarantined_drums(self) -> tuple[str, ...]:
        """Return sorted drum IDs currently quarantined in this epoch."""
        return tuple(sorted(self._quarantined_drums.keys()))

    def _quantize(self, value: Decimal) -> str:
        """Format Decimal cleanly to fixed canonical decimal places."""
        quantum = Decimal(self._config.quantize_places)
        q_val = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
        if q_val == Decimal("0"):
            q_val = Decimal("0").quantize(quantum)
        return format(q_val, "f")

    def reset_epoch(
        self,
        new_epoch: int,
        restored_baseline: str | None = None,
    ) -> None:
        """Atomically fence gate to a new epoch and clear quarantine state."""
        self._active_epoch = int(new_epoch)
        self._quarantined_drums.clear()
        if restored_baseline is None:
            self._baseline_index = None
            self._observations = 0
        else:
            self._baseline_index = Decimal(restored_baseline)
            self._observations = 1

    def retain_quarantine(self, drum_id: str, reason: str = "restored_from_checkpoint") -> None:
        """Re-arm a quarantine after rollback so the prior hold posture is restored."""
        clean_drum = drum_id.strip().upper()
        if clean_drum:
            self._quarantined_drums[clean_drum] = reason

    def safe_normalized_weights(
        self,
        raw_scores: dict[str, Decimal | float | str],
    ) -> dict[str, Decimal]:
        """Compute peak-shifted exponential risk weights safe against overflow/underflow."""
        if not raw_scores:
            return {}

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            ordered_keys = sorted(raw_scores.keys())
            dec_scores: dict[str, Decimal] = {}
            for key in ordered_keys:
                val = raw_scores[key]
                dec_scores[key] = (
                    val
                    if isinstance(val, Decimal)
                    else Decimal(repr(val) if isinstance(val, float) else str(val))
                )

            peak = max(dec_scores.values())
            floor_cutoff = Decimal("-400")
            exps: dict[str, Decimal] = {}
            total_exp = Decimal("0")

            for key in ordered_keys:
                shifted = dec_scores[key] - peak
                if shifted < floor_cutoff:
                    term = Decimal("0")
                else:
                    term = shifted.exp()
                exps[key] = term
                total_exp += term

            if total_exp <= Decimal("0"):
                uniform = Decimal("1") / Decimal(len(ordered_keys))
                return {key: uniform for key in ordered_keys}

            return {key: exps[key] / total_exp for key in ordered_keys}

    @staticmethod
    def _median_decimal(values: list[Decimal]) -> Decimal:
        """Compute exact median of a non-empty list of Decimals."""
        ordered = sorted(values)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 1:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / Decimal("2")

    def evaluate_snapshot(
        self,
        snapshot: LotReductionSnapshot,
        raw_severity_overrides: dict[str, float] | None = None,
    ) -> ScorchGateVerdict:
        """Assess cross-batch drift and isolate outlier roasting drums."""
        if snapshot.profile_epoch != self._active_epoch:
            raise ValueError(
                f"Epoch fence violation in scorch gate: got {snapshot.profile_epoch}, "
                f"active {self._active_epoch}"
            )

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            batch_index = Decimal(snapshot.caramelization_index)
            drift_limit = Decimal(self._config.drift_z_threshold)
            quarantine_limit = Decimal(self._config.quarantine_score_limit)
            extreme_cap = Decimal(self._config.extreme_temp_z_cap)
            alpha = Decimal(self._config.ema_alpha)

            if self._baseline_index is None:
                prior_baseline = batch_index
                drift_delta = Decimal("0")
                drift_alert = False
                self._baseline_index = batch_index
                self._observations = 1
            else:
                prior_baseline = self._baseline_index
                drift_delta = abs(batch_index - prior_baseline)
                drift_alert = drift_delta > drift_limit
                if not drift_alert:
                    self._baseline_index = alpha * batch_index + (Decimal("1") - alpha) * prior_baseline
                self._observations += 1

            return self._score_drums(
                snapshot=snapshot,
                batch_index=batch_index,
                prior_baseline=prior_baseline,
                drift_delta=drift_delta,
                drift_alert=drift_alert,
                quarantine_limit=quarantine_limit,
                extreme_cap=extreme_cap,
                raw_severity_overrides=raw_severity_overrides,
            )

    def preview_snapshot(
        self,
        snapshot: LotReductionSnapshot,
        raw_severity_overrides: dict[str, float] | None = None,
    ) -> ScorchGateVerdict:
        """Evaluate a snapshot without mutating EMA baseline, observations, or quarantine.

        Used to detect scorched drums on a candidate batch *before* the formal
        model is touched, so an alerted roast can be isolated and re-evaluated
        on a clean snapshot without polluting either the model or the gate.
        """
        if snapshot.profile_epoch != self._active_epoch:
            raise ValueError(
                f"Epoch fence violation in scorch gate: got {snapshot.profile_epoch}, "
                f"active {self._active_epoch}"
            )

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            batch_index = Decimal(snapshot.caramelization_index)
            drift_limit = Decimal(self._config.drift_z_threshold)
            quarantine_limit = Decimal(self._config.quarantine_score_limit)
            extreme_cap = Decimal(self._config.extreme_temp_z_cap)

            if self._baseline_index is None:
                prior_baseline = batch_index
                drift_delta = Decimal("0")
                drift_alert = False
            else:
                prior_baseline = self._baseline_index
                drift_delta = abs(batch_index - prior_baseline)
                drift_alert = drift_delta > drift_limit

            return self._score_drums(
                snapshot=snapshot,
                batch_index=batch_index,
                prior_baseline=prior_baseline,
                drift_delta=drift_delta,
                drift_alert=drift_alert,
                quarantine_limit=quarantine_limit,
                extreme_cap=extreme_cap,
                raw_severity_overrides=raw_severity_overrides,
                mutate_quarantine=False,
            )

    def _score_drums(
        self,
        snapshot: LotReductionSnapshot,
        batch_index: Decimal,
        prior_baseline: Decimal,
        drift_delta: Decimal,
        drift_alert: bool,
        quarantine_limit: Decimal,
        extreme_cap: Decimal,
        raw_severity_overrides: dict[str, float] | None = None,
        mutate_quarantine: bool = True,
    ) -> ScorchGateVerdict:
        """Score per-drum risk, optionally retaining quarantine state on commit."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            drum_ids = sorted(snapshot.per_drum_caramel.keys())
            if not drum_ids:
                return ScorchGateVerdict(
                    profile_epoch=self._active_epoch,
                    batch_caramel_index=self._quantize(batch_index),
                    baseline_caramel_index=self._quantize(prior_baseline),
                    drift_delta=self._quantize(drift_delta),
                    drift_alert=drift_alert,
                    quarantined_drums=self.quarantined_drums,
                    drum_scores=(),
                    weight_sum_check=self._quantize(Decimal("0")),
                )

            drum_caramel_dec = {
                drum: Decimal(snapshot.per_drum_caramel[drum]) for drum in drum_ids
            }
            median_caramel = self._median_decimal(list(drum_caramel_dec.values()))

            raw_risk_scores: dict[str, Decimal] = {}
            deviations: dict[str, Decimal] = {}
            for drum in drum_ids:
                dev = abs(drum_caramel_dec[drum] - median_caramel)
                deviations[drum] = dev
                if raw_severity_overrides and drum in raw_severity_overrides:
                    raw_risk_scores[drum] = Decimal(repr(raw_severity_overrides[drum]))
                else:
                    raw_risk_scores[drum] = dev

            norm_weights = self.safe_normalized_weights(raw_risk_scores)
            weight_sum = sum(norm_weights.values(), Decimal("0"))

            drum_scores: list[DrumRiskScore] = []
            can_quarantine_relative = len(drum_ids) >= self._config.min_drums_for_quarantine
            preview_quarantined = set(self._quarantined_drums.keys())

            for drum in drum_ids:
                score_val = drum_caramel_dec[drum]
                dev = deviations[drum]
                quarantined = False
                reason = "nominal"

                if abs(score_val) > extreme_cap:
                    quarantined = True
                    reason = "extreme_caramelization_spike"
                elif can_quarantine_relative and dev > quarantine_limit:
                    quarantined = True
                    reason = "cross_drum_scorch_outlier"

                if quarantined:
                    if mutate_quarantine:
                        self._quarantined_drums[drum] = reason
                    else:
                        preview_quarantined.add(drum)
                elif drum in self._quarantined_drums:
                    quarantined = True
                    reason = f"retained:{self._quarantined_drums[drum]}"
                    if not mutate_quarantine:
                        preview_quarantined.add(drum)

                drum_scores.append(
                    DrumRiskScore(
                        drum_id=drum,
                        sample_count=snapshot.per_drum_counts.get(drum, 0),
                        caramel_score=self._quantize(score_val),
                        deviation_from_median=self._quantize(dev),
                        normalized_risk_weight=self._quantize(norm_weights[drum]),
                        quarantined=quarantined,
                        reason=reason,
                    )
                )

            effective_quarantine = (
                self.quarantined_drums
                if mutate_quarantine
                else tuple(sorted(preview_quarantined))
            )
            return ScorchGateVerdict(
                profile_epoch=self._active_epoch,
                batch_caramel_index=self._quantize(batch_index),
                baseline_caramel_index=self._quantize(prior_baseline),
                drift_delta=self._quantize(drift_delta),
                drift_alert=drift_alert,
                quarantined_drums=effective_quarantine,
                drum_scores=tuple(drum_scores),
                weight_sum_check=self._quantize(weight_sum),
            )
