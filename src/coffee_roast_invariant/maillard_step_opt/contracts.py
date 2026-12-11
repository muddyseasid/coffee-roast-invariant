"""Contracts for cosine-annealed Maillard caramelization gradient optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OptimizerConfig:
    """Hyperparameters for cosine-annealed L2-clipped gradient updates."""

    base_lr: str = "0.08"
    min_lr: str = "0.005"
    cosine_horizon_steps: int = 24
    l2_clip_norm: str = "1.5"
    weight_decay: str = "0.001"
    decimal_precision: int = 28
    quantize_places: str = "0.000000000001"
    initial_weights: tuple[str, str, str, str] = ("0.45", "-0.15", "0.25", "0.15")


@dataclass(frozen=True)
class CaramelModelWeights:
    """Current optimizer state and staged micro-batch counter."""

    profile_epoch: int
    step_index: int
    weights: tuple[str, str, str, str]
    last_lr: str
    last_grad_norm: str
    was_clipped: bool
    staged_micro_batches: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize current model weight state for checkpoints and API output."""
        return {
            "profile_epoch": self.profile_epoch,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "last_lr": self.last_lr,
            "last_grad_norm": self.last_grad_norm,
            "was_clipped": self.was_clipped,
            "staged_micro_batches": self.staged_micro_batches,
        }


@dataclass(frozen=True)
class OptimizerStepResult:
    """Outcome of applying a cosine-annealed gradient update step."""

    profile_epoch: int
    step_index: int
    applied_lr: str
    raw_grad_norm: str
    clipped_grad_norm: str
    was_clipped: bool
    weights_before: tuple[str, str, str, str]
    weights_after: tuple[str, str, str, str]
    weight_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize step result into a JSON-compatible dictionary."""
        return {
            "profile_epoch": self.profile_epoch,
            "step_index": self.step_index,
            "applied_lr": self.applied_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "weights_before": list(self.weights_before),
            "weights_after": list(self.weights_after),
            "weight_digest": self.weight_digest,
        }
