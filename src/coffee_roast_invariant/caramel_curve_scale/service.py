"""Midpoint-anchored shift-invariant scaling for hot-air bean roast telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field as dataclasses_field
from decimal import Decimal, localcontext
from typing import Callable, Sequence

from coffee_roast_invariant.caramel_curve_scale.contracts import (
    CurveScaleAnchor,
    ScaleConfig,
    ScaledRoastFeature,
)
from coffee_roast_invariant.roaster_drum_intake.contracts import AcceptedRoastSample


@dataclass
class _FeatureAccumulator:
    """Streaming sufficient statistics for one scaled feature within an epoch.

    Raw observations are retained so :meth:`finalize` reproduces the exact
    balanced pairwise-merge summation of a full-batch fit (bit-for-bit identical
    anchors regardless of micro-batch split). Running extrema are maintained
    incrementally; the anchor is materialized only when the lot is finalized, so
    intermediate micro-batch commits never recompute over the whole lot.
    """

    values: list[Decimal] = dataclasses_field(default_factory=list)
    low: Decimal | None = None
    high: Decimal | None = None

    def add(self, value: Decimal) -> None:
        """Fold one observation and update the running extrema."""
        self.values.append(value)
        if self.low is None or value < self.low:
            self.low = value
        if self.high is None or value > self.high:
            self.high = value

    def finalize(
        self,
        epsilon: Decimal,
        pairwise_sum: Callable[[list[Decimal]], Decimal],
    ) -> tuple[Decimal, Decimal, Decimal, Decimal, bool]:
        """Return (midpoint, mean_offset, half_span, std, is_zero_variance)."""
        if not self.values or self.low is None or self.high is None:
            return Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), True
        midpoint = (self.low + self.high) / Decimal("2")
        half_span = (self.high - self.low) / Decimal("2")
        deltas = [value - midpoint for value in self.values]
        count_dec = Decimal(len(deltas))
        mean_offset = pairwise_sum(deltas) / count_dec
        sq_residuals = [(delta - mean_offset) * (delta - mean_offset) for delta in deltas]
        variance = pairwise_sum(sq_residuals) / count_dec
        if variance <= Decimal("0"):
            return midpoint, mean_offset, half_span, Decimal("0"), True
        std_dev = variance.sqrt()
        return midpoint, mean_offset, half_span, std_dev, std_dev <= epsilon


class ScaleAnchorAccumulator:
    """Accumulates scale anchor statistics across micro-batches within one epoch.

    Folding micro-batch chunks in sequence yields the exact same anchor as
    fitting the full batch at once, so split-batch and whole-batch predictions
    reconcile even when the bean-temperature baseline is raised while airflow
    stays constant.
    """

    def __init__(self, config: ScaleConfig, profile_epoch: int) -> None:
        self._config = config
        self._profile_epoch = int(profile_epoch)
        self._temp = _FeatureAccumulator()
        self._airflow = _FeatureAccumulator()
        self._ror = _FeatureAccumulator()
        self._sample_count = 0

    @property
    def profile_epoch(self) -> int:
        """Return the epoch these accumulated statistics are fenced to."""
        return self._profile_epoch

    @property
    def sample_count(self) -> int:
        """Return number of observations folded since the last epoch reset."""
        return self._sample_count

    def reset(self, profile_epoch: int) -> None:
        """Discard all accumulated statistics and fence to a new epoch."""
        self._profile_epoch = int(profile_epoch)
        self._temp = _FeatureAccumulator()
        self._airflow = _FeatureAccumulator()
        self._ror = _FeatureAccumulator()
        self._sample_count = 0

    def fold(self, samples: Sequence[AcceptedRoastSample]) -> int:
        """Fold canonically ordered samples into the running anchor statistics."""
        ordered = sorted(samples, key=lambda item: item.canonical_key)
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for sample in ordered:
                self._temp.add(Decimal(repr(sample.bean_temp_c)))
                self._airflow.add(Decimal(repr(sample.exhaust_airflow_cfm)))
                self._ror.add(Decimal(repr(sample.rate_of_rise_cpm)))
                self._sample_count += 1
        return self._sample_count

    @staticmethod
    def _pairwise_sum(values: list[Decimal]) -> Decimal:
        """Sum Decimal sequence using a deterministic balanced binary tree."""
        if not values:
            return Decimal("0")
        level = list(values)
        while len(level) > 1:
            level = [
                level[i] + level[i + 1] if i + 1 < len(level) else level[i]
                for i in range(0, len(level), 2)
            ]
        return level[0]

    def build_partial_anchor(self, samples: Sequence[AcceptedRoastSample]) -> CurveScaleAnchor:
        """Build an O(batch-size) anchor from only this micro-batch's samples.

        Intermediate (non-finalizing) commits use this cheap anchor so they
        never scan the accumulated whole-lot values. The lot-final commit calls
        :meth:`build_anchor` over every retained sample for exact whole-batch
        parity. The returned anchor is still midpoint-centered and therefore
        shift-invariant on its own micro-batch window.
        """
        ordered = sorted(samples, key=lambda item: item.canonical_key)
        if not ordered:
            return self.build_anchor()
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            epsilon = Decimal(self._config.epsilon)
            temps = [Decimal(repr(item.bean_temp_c)) for item in ordered]
            airflows = [Decimal(repr(item.exhaust_airflow_cfm)) for item in ordered]
            rors = [Decimal(repr(item.rate_of_rise_cpm)) for item in ordered]
            local_temp = _FeatureAccumulator()
            local_air = _FeatureAccumulator()
            local_ror = _FeatureAccumulator()
            for value in temps:
                local_temp.add(value)
            for value in airflows:
                local_air.add(value)
            for value in rors:
                local_ror.add(value)
            t_mid, t_off, t_span, t_std, t_zero = local_temp.finalize(epsilon, self._pairwise_sum)
            a_mid, a_off, _, a_std, a_zero = local_air.finalize(epsilon, self._pairwise_sum)
            r_mid, r_off, _, r_std, r_zero = local_ror.finalize(epsilon, self._pairwise_sum)
            zero_feats: list[str] = []
            if t_zero:
                zero_feats.append("bean_temp_c")
            if a_zero:
                zero_feats.append("exhaust_airflow_cfm")
            if r_zero:
                zero_feats.append("rate_of_rise_cpm")
            return CurveScaleAnchor(
                profile_epoch=self._profile_epoch,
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

    def build_anchor(self) -> CurveScaleAnchor:
        """Materialize the deterministic epoch-wide anchor from accumulations."""
        if self._sample_count == 0:
            return CurveScaleAnchor(
                profile_epoch=self._profile_epoch,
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
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            epsilon = Decimal(self._config.epsilon)
            t_mid, t_off, t_span, t_std, t_zero = self._temp.finalize(epsilon, self._pairwise_sum)
            a_mid, a_off, _, a_std, a_zero = self._airflow.finalize(epsilon, self._pairwise_sum)
            r_mid, r_off, _, r_std, r_zero = self._ror.finalize(epsilon, self._pairwise_sum)
            zero_feats: list[str] = []
            if t_zero:
                zero_feats.append("bean_temp_c")
            if a_zero:
                zero_feats.append("exhaust_airflow_cfm")
            if r_zero:
                zero_feats.append("rate_of_rise_cpm")
            return CurveScaleAnchor(
                profile_epoch=self._profile_epoch,
                sample_count=self._sample_count,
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


class CaramelCurveScaleService:
    """Centers and normalizes roast curves around min-max midpoints in Decimal."""

    def __init__(self, config: ScaleConfig | None = None, active_epoch: int = 1) -> None:
        self._config = config or ScaleConfig()
        self._active_epoch = int(active_epoch)
        self._cached_anchor: CurveScaleAnchor | None = None
        self._accumulator = ScaleAnchorAccumulator(self._config, self._active_epoch)

    @property
    def active_epoch(self) -> int:
        """Return the currently fenced profile epoch."""
        return self._active_epoch

    @property
    def cached_anchor(self) -> CurveScaleAnchor | None:
        """Return the most recently fitted anchor for the active epoch."""
        return self._cached_anchor

    @property
    def accumulator(self) -> ScaleAnchorAccumulator:
        """Expose the cross-micro-batch anchor accumulator for staged commits."""
        return self._accumulator

    def reset_epoch(self, new_epoch: int) -> None:
        """Advance or restore the active profile epoch and discard stale anchors."""
        self._active_epoch = int(new_epoch)
        self._cached_anchor = None
        self._accumulator.reset(new_epoch)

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

    def accumulate_and_transform(
        self,
        samples: Sequence[AcceptedRoastSample],
        profile_epoch: int | None = None,
    ) -> tuple[CurveScaleAnchor, tuple[ScaledRoastFeature, ...]]:
        """Fold samples into the epoch-wide accumulator, then transform against it.

        Splitting one logical batch across several micro-batch commits and
        calling this method each time produces, at the final commit, the exact
        same anchor and per-sample features as transforming the whole batch in
        a single call.
        """
        epoch = self._active_epoch if profile_epoch is None else int(profile_epoch)
        if epoch != self._active_epoch:
            raise ValueError(
                f"Epoch fence violation in scaler: got {epoch}, active {self._active_epoch}"
            )
        self._accumulator.fold(samples)
        anchor = self._accumulator.build_anchor()
        self._cached_anchor = anchor
        scaled = self.transform_samples(samples, anchor)
        return anchor, scaled
