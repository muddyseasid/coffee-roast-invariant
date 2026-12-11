"""Batch-invariant multi-drum hot-air coffee bean roasting aggregation engine."""

from coffee_roast_invariant.bean_lot_reducer import (
    BeanLotReducerService,
    LotReductionSnapshot,
)
from coffee_roast_invariant.caramel_curve_scale import (
    CaramelCurveScaleService,
    CurveScaleAnchor,
)
from coffee_roast_invariant.maillard_step_opt import (
    CaramelModelWeights,
    MaillardStepOptService,
)
from coffee_roast_invariant.pipeline import RoastBatchPipeline
from coffee_roast_invariant.roast_ckpt_store import (
    RoastCheckpointRecord,
    RoastCkptStoreService,
)
from coffee_roast_invariant.roast_parity_suite import RoastParitySuiteService
from coffee_roast_invariant.roaster_drum_intake import (
    RoasterDrumIntakeService,
    RoastTelemetryPoint,
)
from coffee_roast_invariant.scorch_anomaly_gate import (
    ScorchAnomalyGateService,
    ScorchGateVerdict,
)

__version__ = "0.1.0"

__all__ = [
    "BeanLotReducerService",
    "CaramelCurveScaleService",
    "CaramelModelWeights",
    "CurveScaleAnchor",
    "LotReductionSnapshot",
    "MaillardStepOptService",
    "RoastBatchPipeline",
    "RoastCheckpointRecord",
    "RoastCkptStoreService",
    "RoastParitySuiteService",
    "RoastTelemetryPoint",
    "RoasterDrumIntakeService",
    "ScorchAnomalyGateService",
    "ScorchGateVerdict",
    "__version__",
]
