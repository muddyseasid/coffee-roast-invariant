"""Cosine-annealed micro-batch optimizer with L2 clipping and rollback wipe."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from coffee_roast_invariant.bean_lot_reducer.contracts import LotReductionSnapshot
from coffee_roast_invariant.maillard_step_opt.contracts import (
    CaramelModelWeights,
    OptimizerConfig,
    OptimizerStepResult,
)


class MaillardStepOptService:
    """Updates caramelization regression weights with epoch fencing and clipping."""

    def __init__(self, config: OptimizerConfig | None = None, active_epoch: int = 1) -> None:
        self._config = config or OptimizerConfig()
        self._active_epoch = int(active_epoch)
        self._step_index = 0
        self._weights: tuple[Decimal, Decimal, Decimal, Decimal] = tuple(
            Decimal(val) for val in self._config.initial_weights
        )
        self._last_lr = Decimal(self._config.base_lr)
        self._last_grad_norm = Decimal("0")
        self._was_clipped = False
        self._staged_weights_and_grads: list[
            tuple[Decimal, tuple[Decimal, Decimal, Decimal, Decimal]]
        ] = []

    @property
    def active_epoch(self) -> int:
        """Return currently fenced profile epoch."""
        return self._active_epoch

    @property
    def step_index(self) -> int:
        """Return number of committed gradient updates."""
        return self._step_index

    @property
    def staged_count(self) -> int:
        """Return number of staged micro-batch gradient buffers awaiting commit."""
        return len(self._staged_weights_and_grads)

    def _quantize(self, value: Decimal) -> str:
        """Quantize a Decimal deterministically to fixed decimal places."""
        quantum = Decimal(self._config.quantize_places)
        q_val = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
        if q_val == Decimal("0"):
            q_val = Decimal("0").quantize(quantum)
        return format(q_val, "f")

    def current_weights_tuple(self) -> tuple[str, str, str, str]:
        """Return current weights as canonically quantized strings."""
        return tuple(self._quantize(val) for val in self._weights)

    def snapshot_state(self) -> CaramelModelWeights:
        """Capture current optimizer weights and staged buffer count."""
        return CaramelModelWeights(
            profile_epoch=self._active_epoch,
            step_index=self._step_index,
            weights=self.current_weights_tuple(),
            last_lr=self._quantize(self._last_lr),
            last_grad_norm=self._quantize(self._last_grad_norm),
            was_clipped=self._was_clipped,
            staged_micro_batches=len(self._staged_weights_and_grads),
        )

    def cosine_lr(self, step_idx: int) -> Decimal:
        """Compute deterministic cosine-annealed learning rate for a step index."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            base_lr = Decimal(self._config.base_lr)
            min_lr = Decimal(self._config.min_lr)
            horizon = max(1, int(self._config.cosine_horizon_steps))
            clamped_step = min(max(0, int(step_idx)), horizon)
            cos_term = Decimal(repr(math.cos(math.pi * clamped_step / horizon)))
            half = Decimal("0.5")
            return min_lr + half * (base_lr - min_lr) * (Decimal("1") + cos_term)

    def stage_gradient(self, snapshot: LotReductionSnapshot) -> int:
        """Stage a reduced lot gradient into the active epoch accumulator."""
        if snapshot.profile_epoch != self._active_epoch:
            raise ValueError(
                f"Epoch fence violation in optimizer: got {snapshot.profile_epoch}, "
                f"active {self._active_epoch}"
            )
        weight_total = Decimal(snapshot.weight_total)
        if snapshot.active_count <= 0 or weight_total <= Decimal("0"):
            return len(self._staged_weights_and_grads)

        grad_sums = tuple(Decimal(val) for val in snapshot.grad_sums)
        self._staged_weights_and_grads.append((weight_total, grad_sums))
        return len(self._staged_weights_and_grads)

    def clear_staged(self) -> int:
        """Discard all uncommitted micro-batch gradients and return count cleared."""
        cleared = len(self._staged_weights_and_grads)
        self._staged_weights_and_grads.clear()
        return cleared

    def _compute_weight_digest(self, weights_q: tuple[str, str, str, str]) -> str:
        """Hash quantized weights and step metadata for parity verification."""
        payload = {
            "epoch": self._active_epoch,
            "step_index": self._step_index,
            "weights": list(weights_q),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def apply_step(
        self,
        profile_epoch: int | None = None,
        snapshot: LotReductionSnapshot | None = None,
    ) -> OptimizerStepResult:
        """Combine staged gradients, apply L2 clip + cosine LR, and advance weights."""
        epoch = self._active_epoch if profile_epoch is None else int(profile_epoch)
        if epoch != self._active_epoch:
            raise ValueError(
                f"Epoch fence violation in optimizer step: got {epoch}, active {self._active_epoch}"
            )
        if snapshot is not None:
            self.stage_gradient(snapshot)

        weights_before = self.current_weights_tuple()

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            lr = self.cosine_lr(self._step_index)
            clip_limit = Decimal(self._config.l2_clip_norm)
            decay = Decimal(self._config.weight_decay)

            total_weight = sum(
                (wt for wt, _ in self._staged_weights_and_grads),
                Decimal("0"),
            )
            if total_weight <= Decimal("0"):
                self._last_lr = lr
                self._last_grad_norm = Decimal("0")
                self._was_clipped = False
                self._staged_weights_and_grads.clear()
                return OptimizerStepResult(
                    profile_epoch=self._active_epoch,
                    step_index=self._step_index,
                    applied_lr=self._quantize(lr),
                    raw_grad_norm=self._quantize(Decimal("0")),
                    clipped_grad_norm=self._quantize(Decimal("0")),
                    was_clipped=False,
                    weights_before=weights_before,
                    weights_after=weights_before,
                    weight_digest=self._compute_weight_digest(weights_before),
                )

            mean_grads: list[Decimal] = []
            for dim in range(4):
                dim_sum = sum(
                    (g_vec[dim] for _, g_vec in self._staged_weights_and_grads),
                    Decimal("0"),
                )
                mean_grads.append(dim_sum / total_weight)

            norm_sq = sum((g * g for g in mean_grads), Decimal("0"))
            raw_norm = norm_sq.sqrt() if norm_sq > Decimal("0") else Decimal("0")

            was_clipped = raw_norm > clip_limit
            if was_clipped and raw_norm > Decimal("0"):
                scale = clip_limit / raw_norm
                clipped_grads = [g * scale for g in mean_grads]
                clipped_norm = clip_limit
            else:
                clipped_grads = mean_grads
                clipped_norm = raw_norm

            updated: list[Decimal] = []
            for w_cur, g_val in zip(self._weights, clipped_grads):
                decayed = w_cur * (Decimal("1") - lr * decay)
                updated.append(decayed - lr * g_val)

            self._weights = (updated[0], updated[1], updated[2], updated[3])
            self._step_index += 1
            self._last_lr = lr
            self._last_grad_norm = raw_norm
            self._was_clipped = was_clipped
            self._staged_weights_and_grads.clear()

            weights_after = self.current_weights_tuple()
            return OptimizerStepResult(
                profile_epoch=self._active_epoch,
                step_index=self._step_index,
                applied_lr=self._quantize(lr),
                raw_grad_norm=self._quantize(raw_norm),
                clipped_grad_norm=self._quantize(clipped_norm),
                was_clipped=was_clipped,
                weights_before=weights_before,
                weights_after=weights_after,
                weight_digest=self._compute_weight_digest(weights_after),
            )

    def noop_step(
        self,
        profile_epoch: int | None = None,
    ) -> OptimizerStepResult:
        """Record a model-skipped batch without changing weights or step index.

        Alerted or held roasts must not train the formal model, so the
        checkpoint still captures a well-formed optimizer result while weights,
        step counter, and gradient buffers remain exactly as they were.
        """
        epoch = self._active_epoch if profile_epoch is None else int(profile_epoch)
        if epoch != self._active_epoch:
            raise ValueError(
                f"Epoch fence violation in optimizer step: got {epoch}, active {self._active_epoch}"
            )
        self._staged_weights_and_grads.clear()
        weights = self.current_weights_tuple()
        self._last_lr = self.cosine_lr(self._step_index)
        self._last_grad_norm = Decimal("0")
        self._was_clipped = False
        return OptimizerStepResult(
            profile_epoch=self._active_epoch,
            step_index=self._step_index,
            applied_lr=self._quantize(self._last_lr),
            raw_grad_norm=self._quantize(Decimal("0")),
            clipped_grad_norm=self._quantize(Decimal("0")),
            was_clipped=False,
            weights_before=weights,
            weights_after=weights,
            weight_digest=self._compute_weight_digest(weights),
        )

    def reset_to_checkpoint(
        self,
        new_profile_epoch: int,
        step_index: int,
        weights: tuple[str, str, str, str],
    ) -> CaramelModelWeights:
        """Atomically wipe staged accumulators and restore checkpoint weights."""
        if len(weights) != 4:
            raise ValueError("weights must contain exactly 4 elements")
        self._staged_weights_and_grads.clear()
        self._active_epoch = int(new_profile_epoch)
        self._step_index = int(step_index)
        self._weights = tuple(Decimal(val) for val in weights)
        self._last_grad_norm = Decimal("0")
        self._was_clipped = False
        return self.snapshot_state()
