"""Midpoint-anchored shift-invariant scaling for hot-air bean roast telemetry."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Sequence

from coffee_roast_invariant.caramel_curve_scale.contracts import (
    CurveScaleAnchor,
    ScaleConfig,
    ScaledRoastFeature,
)
from coffee_roast_invariant.roaster_drum_intake.contracts import AcceptedRoastSample


class CaramelCurveScaleService:
    """Centers and normalizes roast curves around min-max midpoints in Decimal."""

    def __init__(self, config: ScaleConfig | None = None, active_epoch: int = 1) -> None:
        self._config = config or ScaleConfig()
        self._active_epoch = int(active_epoch)
        self._cached_anchor: CurveScaleAnchor | None = None

    @property
    def active_epoch(self) -> int:
        """Return the currently fenced profile epoch."""
        return self._active_epoch

    @property
    def cached_anchor(self) -> CurveScaleAnchor | None:
        """Return the most recently fitted anchor for the active epoch."""
        return self._cached_anchor

    def reset_epoch(self, new_epoch: int) -> None:
        """Advance or restore the active profile epoch and discard stale anchors."""
        self._active_epoch = int(new_epoch)
        self._cached_anchor = None

    @staticmethod
    def _to_decimal(value: float | str) -> Decimal:
        """Convert numeric value into exact Decimal representation via repr."""
        if isinstance(value, str):
            return Decimal(value)
        return Decimal(repr(value))

    @staticmethod
    def _pairwise_sum(values: list[Decimal]) -> Decimal:
        """Sum Decimal sequence using a deterministic balanced binary tree."""
        if not values:
            return Decimal("0")
        level = list(values)
        while len(level) > 1:
            next_level: list[Decimal] = []
            idx = 0
            limit = len(level)
            while idx < limit:
                if idx + 1 < limit:
                    next_level.append(level[idx] + level[idx + 1])
                else:
                    next_level.append(level[idx])
                idx += 2
            level = next_level
        return level[0]

    def _compute_midpoint_stats(
        self,
        values: list[Decimal],
        epsilon: Decimal,
    ) -> tuple[Decimal, Decimal, Decimal, Decimal, bool]:
        """Compute shift-invariant midpoint, mean offset, half-span, and std."""
        low = min(values)
        high = max(values)
        midpoint = (low + high) / Decimal("2")
        half_span = (high - low) / Decimal("2")

        deltas = [val - midpoint for val in values]
        count_dec = Decimal(len(deltas))
        mean_offset = self._pairwise_sum(deltas) / count_dec

        sq_residuals = [(delta - mean_offset) * (delta - mean_offset) for delta in deltas]
        variance = self._pairwise_sum(sq_residuals) / count_dec
        if variance <= Decimal("0"):
            return midpoint, mean_offset, half_span, Decimal("0"), True

        std_dev = variance.sqrt()
        is_zero_var = std_dev <= epsilon
        return midpoint, mean_offset, half_span, std_dev, is_zero_var

    def _saturate(self, raw_z: Decimal, bound: Decimal) -> Decimal:
        """Apply smooth bounded compression keeping extreme spikes within (-bound, bound)."""
        denom = Decimal("1") + abs(raw_z)
        return (bound * raw_z) / denom

    def fit_anchor(
        self,
        samples: Sequence[AcceptedRoastSample],
        profile_epoch: int | None = None,
    ) -> CurveScaleAnchor:
        """Fit a shift-invariant scale anchor over canonically sorted roast samples."""
        epoch = self._active_epoch if profile_epoch is None else int(profile_epoch)
        if epoch != self._active_epoch:
            raise ValueError(
                f"Epoch fence violation in scaler: got {epoch}, active {self._active_epoch}"
            )

        if not samples:
            empty_anchor = CurveScaleAnchor(
                profile_epoch=epoch,
                sample_count=0,
                temp_midpoint="0",
                temp_mean_offset="0",
                temp_half_span="0",
                temp_std="0",
                airflow_midpoint="0",
                airflow_mean_offset="0",
                airflow_std="0",
                ror_midpoint="0",
                ror_mean_offset="0",
                ror_std="0",
                zero_variance_features=("bean_temp_c", "exhaust_airflow_cfm", "rate_of_rise_cpm"),
                is_empty=True,
            )
            self._cached_anchor = empty_anchor
            return empty_anchor

        ordered = sorted(samples, key=lambda item: item.canonical_key)
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            epsilon = Decimal(self._config.epsilon)

            temps = [self._to_decimal(item.bean_temp_c) for item in ordered]
            airflows = [self._to_decimal(item.exhaust_airflow_cfm) for item in ordered]
            rors = [self._to_decimal(item.rate_of_rise_cpm) for item in ordered]

            t_mid, t_off, t_span, t_std, t_zero = self._compute_midpoint_stats(temps, epsilon)
            a_mid, a_off, _, a_std, a_zero = self._compute_midpoint_stats(airflows, epsilon)
            r_mid, r_off, _, r_std, r_zero = self._compute_midpoint_stats(rors, epsilon)

            zero_feats: list[str] = []
            if t_zero:
                zero_feats.append("bean_temp_c")
            if a_zero:
                zero_feats.append("exhaust_airflow_cfm")
            if r_zero:
                zero_feats.append("rate_of_rise_cpm")

            anchor = CurveScaleAnchor(
                profile_epoch=epoch,
                sample_count=len(ordered),
                temp_midpoint=str(t_mid),
                temp_mean_offset=str(t_off),
                temp_half_span=str(t_span),
                temp_std=str(t_std),
                airflow_midpoint=str(a_mid),
                airflow_mean_offset=str(a_off),
                airflow_std=str(a_std),
                ror_midpoint=str(r_mid),
                ror_mean_offset=str(r_off),
                ror_std=str(r_std),
                zero_variance_features=tuple(zero_feats),
                is_empty=False,
            )
        self._cached_anchor = anchor
        return anchor

    def transform_samples(
        self,
        samples: Sequence[AcceptedRoastSample],
        anchor: CurveScaleAnchor,
    ) -> tuple[ScaledRoastFeature, ...]:
        """Transform validated roast samples using a fitted midpoint anchor."""
        if anchor.profile_epoch != self._active_epoch:
            raise ValueError(
                f"Stale scale anchor epoch {anchor.profile_epoch} != active {self._active_epoch}"
            )
        if not samples or anchor.is_empty:
            return ()

        ordered = sorted(samples, key=lambda item: item.canonical_key)
        zero_set = set(anchor.zero_variance_features)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            bound = Decimal(self._config.saturation_bound)
            crack_ref = Decimal(self._config.crack_reference_window_s)

            t_mid = Decimal(anchor.temp_midpoint)
            t_off = Decimal(anchor.temp_mean_offset)
            t_std = Decimal(anchor.temp_std)

            a_mid = Decimal(anchor.airflow_midpoint)
            a_off = Decimal(anchor.airflow_mean_offset)
            a_std = Decimal(anchor.airflow_std)

            r_mid = Decimal(anchor.ror_midpoint)
            r_off = Decimal(anchor.ror_mean_offset)
            r_std = Decimal(anchor.ror_std)

            features: list[ScaledRoastFeature] = []
            for sample in ordered:
                if "bean_temp_c" in zero_set:
                    temp_z = Decimal("0")
                else:
                    raw_t = ((self._to_decimal(sample.bean_temp_c) - t_mid) - t_off) / t_std
                    temp_z = self._saturate(raw_t, bound)

                if "exhaust_airflow_cfm" in zero_set:
                    airflow_z = Decimal("0")
                else:
                    raw_a = ((self._to_decimal(sample.exhaust_airflow_cfm) - a_mid) - a_off) / a_std
                    airflow_z = self._saturate(raw_a, bound)

                if "rate_of_rise_cpm" in zero_set:
                    ror_z = Decimal("0")
                else:
                    raw_r = ((self._to_decimal(sample.rate_of_rise_cpm) - r_mid) - r_off) / r_std
                    ror_z = self._saturate(raw_r, bound)

                raw_crack = self._to_decimal(sample.first_crack_offset_s) / crack_ref
                crack_progress = self._saturate(raw_crack, Decimal("2.0"))

                caramel_signal = (
                    Decimal("0.55") * temp_z
                    - Decimal("0.15") * airflow_z
                    + Decimal("0.20") * ror_z
                    + Decimal("0.25") * crack_progress
                )

                features.append(
                    ScaledRoastFeature(
                        canonical_key=sample.canonical_key,
                        drum_id=sample.drum_id,
                        lot_code=sample.lot_code,
                        tick_ms=sample.tick_ms,
                        radix_bucket=sample.radix_bucket,
                        temp_z=str(temp_z),
                        airflow_z=str(airflow_z),
                        ror_z=str(ror_z),
                        crack_progress=str(crack_progress),
                        caramel_signal=str(caramel_signal),
                        weight_kg=str(self._to_decimal(sample.batch_weight_kg)),
                        profile_epoch=anchor.profile_epoch,
                    )
                )

        return tuple(features)

    def fit_and_transform(
        self,
        samples: Sequence[AcceptedRoastSample],
        profile_epoch: int | None = None,
    ) -> tuple[CurveScaleAnchor, tuple[ScaledRoastFeature, ...]]:
        """Fit an anchor and transform samples in one deterministic pass."""
        anchor = self.fit_anchor(samples, profile_epoch=profile_epoch)
        scaled = self.transform_samples(samples, anchor)
        return anchor, scaled
