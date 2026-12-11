"""Contracts and exceptions for the SQLite WAL roast checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class VersionConflictError(RuntimeError):
    """Raised when optimistic checkpoint version locking detects a stale writer."""


class IdempotencyConflictError(ValueError):
    """Raised when a batch key is reused with a different payload digest."""


class CheckpointNotFoundError(KeyError):
    """Raised when a requested checkpoint version does not exist in the ledger."""


@dataclass(frozen=True)
class CheckpointStoreConfig:
    """Storage configuration for SQLite WAL ledger and optional JSON mirror."""

    db_path: str = ":memory:"
    json_mirror_path: str | None = None
    busy_timeout_ms: int = 5000


@dataclass(frozen=True)
class RoastCheckpointRecord:
    """Persisted checkpoint row capturing committed weights and reduction digest."""

    version: int
    profile_epoch: int
    batch_key: str
    payload_hash: str
    step_index: int
    active_count: int
    caramelization_index: str
    weights: tuple[str, str, str, str]
    reduction_digest: str
    quarantined_drums: tuple[str, ...]
    status: str
    created_at_ms: int
    model_applied: bool = True
    drift_alert: bool = False
    release_decision: str = ""
    release_confidence: str = ""
    release_rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert checkpoint record into a JSON-serializable dictionary."""
        return {
            "version": self.version,
            "profile_epoch": self.profile_epoch,
            "batch_key": self.batch_key,
            "payload_hash": self.payload_hash,
            "step_index": self.step_index,
            "active_count": self.active_count,
            "caramelization_index": self.caramelization_index,
            "weights": list(self.weights),
            "reduction_digest": self.reduction_digest,
            "quarantined_drums": list(self.quarantined_drums),
            "status": self.status,
            "created_at_ms": self.created_at_ms,
            "model_applied": self.model_applied,
            "drift_alert": self.drift_alert,
            "release_decision": self.release_decision,
            "release_confidence": self.release_confidence,
            "release_rationale": self.release_rationale,
        }


@dataclass(frozen=True)
class CommitOutcome:
    """Result of committing or idempotently replaying a roast batch checkpoint."""

    committed: bool
    idempotent_replay: bool
    version: int
    profile_epoch: int
    record: RoastCheckpointRecord


@dataclass(frozen=True)
class RetractionRecord:
    """Persisted audit record of a retracted roast drum or lot."""

    retraction_id: int
    profile_epoch: int
    drum_id: str
    lot_code: str
    reason: str
    retracted_count: int
    created_at_ms: int


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of rolling back checkpoints and advancing the fencing epoch."""

    rolled_back_from: int
    restored_version: int
    new_profile_epoch: int
    restored_record: RoastCheckpointRecord
    invalidated_revisions: int
