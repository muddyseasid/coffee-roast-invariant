"""Six-mode parity verification, fault replay, and bounded-memory benchmark subpackage."""

from coffee_roast_invariant.roast_parity_suite.contracts import (
    BenchReport,
    FaultReplayReport,
    ParityModeResult,
    ParitySuiteReport,
    SplitBatchReconcileReport,
)
from coffee_roast_invariant.roast_parity_suite.service import (
    RoastParitySuiteService,
)

__all__ = [
    "BenchReport",
    "FaultReplayReport",
    "ParityModeResult",
    "ParitySuiteReport",
    "RoastParitySuiteService",
    "SplitBatchReconcileReport",
]
