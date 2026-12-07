# -*- coding: utf-8 -*-
"""TopoRisk-ACI: Topological-Risk-Driven Modal Conformal Prediction and Asymmetric Reserve-Aligned Interval Forecasting."""

from .trm_dpc import (
    DispatchScenarioSpec,
    SCENARIO_SPECS,
    assign_dispatch_scenarios,
    TopologicalRiskModalPerceptor,
)
from .nc_drnet import NonCrossingReserveNet, verify_proposition1_duality
from .mk_aci import ModalKernelAdaptiveConformal, weighted_conformal_quantile
from .ieee39_sced import ModifiedIEEE39BusSCED
from .metrics import (
    evaluate_interval_predictions,
    compute_ais_step_series,
    paired_dm_pvalue,
    block_bootstrap_ci,
)

__version__ = "0.9.0-review"
__all__ = [
    "DispatchScenarioSpec",
    "SCENARIO_SPECS",
    "assign_dispatch_scenarios",
    "TopologicalRiskModalPerceptor",
    "NonCrossingReserveNet",
    "verify_proposition1_duality",
    "ModalKernelAdaptiveConformal",
    "weighted_conformal_quantile",
    "ModifiedIEEE39BusSCED",
    "evaluate_interval_predictions",
    "compute_ais_step_series",
    "paired_dm_pvalue",
    "block_bootstrap_ci",
]
