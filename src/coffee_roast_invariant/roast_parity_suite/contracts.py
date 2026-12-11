"""Contracts for multi-mode parity checks, fault replay, and performance benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParityModeResult:
    """Deterministic outputs captured for a single execution topology."""

    mode: str
    active_count: int
    caramelization_index: str
    reduction_digest: str
    final_weights: tuple[str, str, str, str]
    weight_digest: str
    quarantined_drums: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize mode output into JSON-compatible representation."""
        return {
            "mode": self.mode,
            "active_count": self.active_count,
            "caramelization_index": self.caramelization_index,
            "reduction_digest": self.reduction_digest,
            "final_weights": list(self.final_weights),
            "weight_digest": self.weight_digest,
            "quarantined_drums": list(self.quarantined_drums),
        }


@dataclass(frozen=True)
class ParitySuiteReport:
    """Comparison summary across single, micro, full, shuffled, sharded, and padded modes."""

    all_matched: bool
    reference_mode: str
    reference_digest: str
    reference_weights: tuple[str, str, str, str]
    modes: tuple[ParityModeResult, ...]
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity report into JSON-compatible dictionary."""
        return {
            "all_matched": self.all_matched,
            "reference_mode": self.reference_mode,
            "reference_digest": self.reference_digest,
            "reference_weights": list(self.reference_weights),
            "modes": [item.to_dict() for item in self.modes],
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end invariant and recovery audit results."""

    six_mode_parity_ok: bool
    shift_invariance_ok: bool
    causal_cutoff_ok: bool
    idempotent_replay_ok: bool
    optimistic_conflict_fenced: bool
    late_retraction_ok: bool
    rollback_fencing_ok: bool
    extreme_score_safe: bool
    all_passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault replay report for CLI and HTTP inspection."""
        return {
            "six_mode_parity_ok": self.six_mode_parity_ok,
            "shift_invariance_ok": self.shift_invariance_ok,
            "causal_cutoff_ok": self.causal_cutoff_ok,
            "idempotent_replay_ok": self.idempotent_replay_ok,
            "optimistic_conflict_fenced": self.optimistic_conflict_fenced,
            "late_retraction_ok": self.late_retraction_ok,
            "rollback_fencing_ok": self.rollback_fencing_ok,
            "extreme_score_safe": self.extreme_score_safe,
            "all_passed": self.all_passed,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class BenchReport:
    """Throughput, latency, and peak memory benchmark results."""

    total_items: int
    batch_size: int
    batches_run: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    final_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics into JSON-compatible representation."""
        return {
            "total_items": self.total_items,
            "batch_size": self.batch_size,
            "batches_run": self.batches_run,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "final_digest": self.final_digest,
        }


@dataclass(frozen=True)
class SplitBatchReconcileReport:
    """Result of reconciling split micro-batch commits against one whole batch."""

    reconciled: bool
    total_samples: int
    baseline_offset: float
    whole_digest: str
    split_digest: str
    whole_caramelization_index: str
    split_caramelization_index: str
    whole_weights: tuple[str, str, str, str]
    split_weights: tuple[str, str, str, str]
    split_versions: int
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the split-batch reconciliation result for API/CLI use."""
        return {
            "reconciled": self.reconciled,
            "total_samples": self.total_samples,
            "baseline_offset": self.baseline_offset,
            "whole_digest": self.whole_digest,
            "split_digest": self.split_digest,
            "whole_caramelization_index": self.whole_caramelization_index,
            "split_caramelization_index": self.split_caramelization_index,
            "whole_weights": list(self.whole_weights),
            "split_weights": list(self.split_weights),
            "split_versions": self.split_versions,
            "mismatches": list(self.mismatches),
        }
