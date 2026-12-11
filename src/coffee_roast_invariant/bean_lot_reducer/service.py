"""Radix-bucketed canonical pairwise-merge reducer with late-drum retraction."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Sequence

from coffee_roast_invariant.bean_lot_reducer.contracts import (
    LotReductionSnapshot,
    RadixShardAggregate,
    ReducerConfig,
)
from coffee_roast_invariant.caramel_curve_scale.contracts import ScaledRoastFeature


class BeanLotReducerService:
    """Accumulates scaled roast features into radix buckets and reduces deterministically."""

    def __init__(self, config: ReducerConfig | None = None, active_epoch: int = 1) -> None:
        self._config = config or ReducerConfig()
        self._active_epoch = int(active_epoch)
        self._buckets: dict[int, dict[tuple[str, str, int], ScaledRoastFeature]] = {
            idx: {} for idx in range(self._config.radix_buckets)
        }
        self._retracted_keys: set[tuple[str, str, int]] = set()
        self._retracted_drum_lots: set[tuple[str | None, str | None]] = set()

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def active_count(self) -> int:
        return sum(len(entries) for entries in self._buckets.values())

    @property
    def retracted_count(self) -> int:
        return len(self._retracted_keys)

    def reset_epoch(self, new_epoch: int) -> None:
        """Atomically wipe all radix buckets and retraction tombstones on epoch change."""
        self._active_epoch = int(new_epoch)
        self._buckets = {idx: {} for idx in range(self._config.radix_buckets)}
        self._retracted_keys.clear()
        self._retracted_drum_lots.clear()

    def _is_retracted(self, feat: ScaledRoastFeature) -> bool:
        return (
            feat.canonical_key in self._retracted_keys
            or (feat.drum_id, None) in self._retracted_drum_lots
            or (None, feat.lot_code) in self._retracted_drum_lots
            or (feat.drum_id, feat.lot_code) in self._retracted_drum_lots
        )

    def stage_features(
        self,
        features: Sequence[ScaledRoastFeature],
        profile_epoch: int | None = None,
    ) -> int:
        """Insert scaled features into their canonical radix buckets."""
        epoch = self._active_epoch if profile_epoch is None else int(profile_epoch)
        if epoch != self._active_epoch:
            raise ValueError(f"Epoch fence violation in reducer: got {epoch}, active {self._active_epoch}")
        staged = 0
        for feat in features:
            if feat.profile_epoch != self._active_epoch:
                raise ValueError(f"Feature epoch {feat.profile_epoch} != active {self._active_epoch}")
            if self._is_retracted(feat):
                continue
            bucket_id = feat.radix_bucket % self._config.radix_buckets
            self._buckets.setdefault(bucket_id, {})[feat.canonical_key] = feat
            staged += 1
        return staged

    def retract_lot_or_drum(
        self,
        drum_id: str | None = None,
        lot_code: str | None = None,
        keys: Sequence[tuple[str, str, int]] = (),
    ) -> int:
        """Retract previously staged roast samples and record epoch tombstones."""
        clean_drum = drum_id.strip().upper() if drum_id else None
        clean_lot = lot_code.strip().upper() if lot_code else None
        key_set = set(keys)
        if clean_drum is not None or clean_lot is not None:
            self._retracted_drum_lots.add((clean_drum, clean_lot))
        self._retracted_keys.update(key_set)

        removed = 0
        for bucket in self._buckets.values():
            to_delete = [
                key
                for key, feat in bucket.items()
                if key in key_set
                or (
                    (clean_drum is not None or clean_lot is not None)
                    and (clean_drum is None or feat.drum_id == clean_drum)
                    and (clean_lot is None or feat.lot_code == clean_lot)
                )
            ]
            for key in to_delete:
                del bucket[key]
                self._retracted_keys.add(key)
                removed += 1
        return removed

    @staticmethod
    def _pairwise_reduce(values: list[Decimal]) -> Decimal:
        """Reduce Decimals via deterministic balanced binary pairwise merges."""
        if not values:
            return Decimal("0")
        level = list(values)
        while len(level) > 1:
            level = [
                level[i] + level[i + 1] if i + 1 < len(level) else level[i]
                for i in range(0, len(level), 2)
            ]
        return level[0]

    def _quantize(self, value: Decimal) -> str:
        quantum = Decimal(self._config.quantize_places)
        q_val = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
        if q_val == Decimal("0"):
            q_val = Decimal("0").quantize(quantum)
        return format(q_val, "f")

    def reduce_bucket(
        self,
        bucket_id: int,
        model_weights: tuple[str, str, str, str] | None = None,
    ) -> RadixShardAggregate:
        """Reduce a single radix bucket in canonical key order."""
        weights_str = model_weights or self._config.default_weights
        entries = self._buckets.get(bucket_id, {})
        ordered_keys = sorted(entries.keys())
        ordered = [entries[k] for k in ordered_keys]

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            w0, w1, w2, w3 = (Decimal(val) for val in weights_str)
            cols: list[list[Decimal]] = [[] for _ in range(10)]
            drum_caramel: dict[str, list[Decimal]] = {}
            drum_weight: dict[str, list[Decimal]] = {}
            drum_counts: dict[str, int] = {}

            for feat in ordered:
                wt, tz, az = Decimal(feat.weight_kg), Decimal(feat.temp_z), Decimal(feat.airflow_z)
                rz, cp, sig = Decimal(feat.ror_z), Decimal(feat.crack_progress), Decimal(feat.caramel_signal)
                err = (w0 * tz + w1 * az + w2 * rz + w3 * cp) - sig
                row = (wt, wt * sig, tz, az, rz, cp, wt * err * tz, wt * err * az, wt * err * rz, wt * err * cp)
                for idx, val in enumerate(row):
                    cols[idx].append(val)
                drum_caramel.setdefault(feat.drum_id, []).append(wt * sig)
                drum_weight.setdefault(feat.drum_id, []).append(wt)
                drum_counts[feat.drum_id] = drum_counts.get(feat.drum_id, 0) + 1

            sums = [str(self._pairwise_reduce(col)) for col in cols]
            return RadixShardAggregate(
                radix_bucket=bucket_id,
                profile_epoch=self._active_epoch,
                sample_count=len(ordered),
                weight_sum=sums[0],
                caramel_weighted_sum=sums[1],
                temp_z_sum=sums[2],
                airflow_z_sum=sums[3],
                ror_z_sum=sums[4],
                crack_sum=sums[5],
                grad_sums=(sums[6], sums[7], sums[8], sums[9]),
                per_drum_caramel_sums={d: str(self._pairwise_reduce(drum_caramel[d])) for d in sorted(drum_caramel)},
                per_drum_weight_sums={d: str(self._pairwise_reduce(drum_weight[d])) for d in sorted(drum_weight)},
                per_drum_counts={d: drum_counts[d] for d in sorted(drum_counts)},
                canonical_keys=tuple(ordered_keys),
            )

    def merge_aggregates(
        self,
        aggregates: Sequence[RadixShardAggregate],
        profile_epoch: int | None = None,
        retracted_count: int | None = None,
    ) -> LotReductionSnapshot:
        """Merge radix shard aggregates in sorted bucket order into a canonical snapshot."""
        epoch = self._active_epoch if profile_epoch is None else int(profile_epoch)
        for agg in aggregates:
            if agg.profile_epoch != epoch:
                raise ValueError(f"Shard aggregate epoch {agg.profile_epoch} != expected {epoch}")

        ordered = sorted(aggregates, key=lambda item: item.radix_bucket)
        retracted = self.retracted_count if retracted_count is None else int(retracted_count)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            active_count = sum(a.sample_count for a in ordered)
            wt_total = self._pairwise_reduce([Decimal(a.weight_sum) for a in ordered])
            caramel_sum = self._pairwise_reduce([Decimal(a.caramel_weighted_sum) for a in ordered])
            t_sum = self._pairwise_reduce([Decimal(a.temp_z_sum) for a in ordered])
            a_sum = self._pairwise_reduce([Decimal(a.airflow_z_sum) for a in ordered])
            r_sum = self._pairwise_reduce([Decimal(a.ror_z_sum) for a in ordered])
            c_sum = self._pairwise_reduce([Decimal(a.crack_sum) for a in ordered])
            g_sums = tuple(self._pairwise_reduce([Decimal(a.grad_sums[i]) for a in ordered]) for i in range(4))

            if active_count == 0 or wt_total <= Decimal("0"):
                zero_q = self._quantize(Decimal("0"))
                digest = hashlib.sha256(
                    json.dumps({"epoch": epoch, "active_count": 0, "caramelization_index": zero_q}, sort_keys=True).encode("utf-8")
                ).hexdigest()
                return LotReductionSnapshot(
                    profile_epoch=epoch, active_count=0, retracted_count=retracted,
                    weight_total=zero_q, caramelization_index=zero_q, mean_temp_z=zero_q,
                    mean_airflow_z=zero_q, mean_ror_z=zero_q, mean_crack_progress=zero_q,
                    grad_vector=(zero_q, zero_q, zero_q, zero_q), grad_sums=(zero_q, zero_q, zero_q, zero_q),
                    per_drum_caramel={}, per_drum_counts={}, radix_merges=len(ordered), digest=digest,
                )

            cnt = Decimal(active_count)
            q_caramel = self._quantize(caramel_sum / wt_total)
            q_means = (self._quantize(t_sum / cnt), self._quantize(a_sum / cnt), self._quantize(r_sum / cnt), self._quantize(c_sum / cnt))
            grad_vec = tuple(self._quantize(g / wt_total) for g in g_sums)

            all_drums = sorted({d for a in ordered for d in a.per_drum_counts})
            per_drum_caramel: dict[str, str] = {}
            per_drum_counts: dict[str, int] = {}
            for drum in all_drums:
                dc = self._pairwise_reduce([Decimal(a.per_drum_caramel_sums[drum]) for a in ordered if drum in a.per_drum_caramel_sums])
                dw = self._pairwise_reduce([Decimal(a.per_drum_weight_sums[drum]) for a in ordered if drum in a.per_drum_weight_sums])
                per_drum_counts[drum] = sum(a.per_drum_counts.get(drum, 0) for a in ordered)
                per_drum_caramel[drum] = self._quantize(dc / dw) if dw > Decimal("0") else self._quantize(Decimal("0"))

            digest_obj = {
                "epoch": epoch, "active_count": active_count, "caramelization_index": q_caramel,
                "means": list(q_means), "grad_vector": list(grad_vec), "per_drum_caramel": per_drum_caramel,
            }
            digest = hashlib.sha256(json.dumps(digest_obj, sort_keys=True).encode("utf-8")).hexdigest()
            return LotReductionSnapshot(
                profile_epoch=epoch, active_count=active_count, retracted_count=retracted,
                weight_total=self._quantize(wt_total), caramelization_index=q_caramel,
                mean_temp_z=q_means[0], mean_airflow_z=q_means[1], mean_ror_z=q_means[2],
                mean_crack_progress=q_means[3], grad_vector=grad_vec,
                grad_sums=tuple(str(g) for g in g_sums), per_drum_caramel=per_drum_caramel,
                per_drum_counts=per_drum_counts, radix_merges=len(ordered), digest=digest,
            )

    def reduce_all(self, model_weights: tuple[str, str, str, str] | None = None) -> LotReductionSnapshot:
        """Reduce all radix buckets in the active epoch and merge them."""
        aggs = [self.reduce_bucket(bid, model_weights=model_weights) for bid in sorted(self._buckets)]
        return self.merge_aggregates(aggs, profile_epoch=self._active_epoch, retracted_count=self.retracted_count)
