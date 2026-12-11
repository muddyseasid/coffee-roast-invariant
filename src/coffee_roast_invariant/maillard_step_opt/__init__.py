"""Cosine-annealed micro-batch gradient step optimizer subpackage."""

from coffee_roast_invariant.maillard_step_opt.contracts import (
    CaramelModelWeights,
    OptimizerConfig,
    OptimizerStepResult,
)
from coffee_roast_invariant.maillard_step_opt.service import (
    MaillardStepOptService,
)

__all__ = [
    "CaramelModelWeights",
    "MaillardStepOptService",
    "OptimizerConfig",
    "OptimizerStepResult",
]
