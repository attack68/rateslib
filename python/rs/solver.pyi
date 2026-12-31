# SPDX-License-Identifier: LicenseRef-Rateslib-Dual
#
# Copyright (c) 2026 Siffrorna Technology Limited
#
# Dual-licensed: Free Educational Licence or Paid Commercial Licence (commercial/professional use)
# Source-available, not open source.
#
# See LICENSE and https://rateslib.com/py/en/latest/i_licence.html for details,
# and/or contact info (at) rateslib (dot) com
####################################################################################################

from typing import TYPE_CHECKING

from rateslib.instruments import MetricsTrait
from rateslib.curves import CurveMetricsTrait
from rateslib.typing_rateslib import ADOrderStrInt, Number

if TYPE_CHECKING:
    from .ad import SolverResult

class Solver:
    def __init__(
        self,
        mut_curves: list[CurveMetricsMut] | None = None,
        alt_curves: list[CurveMetrics] | None = None,
        instruments: list[Metrics] | None = None,
        s: list[float] | None = None,
        id: str | None = None,
        fx: FXRateMetrics | None = None,
        weights: list[float] | None = None,
        algorithm: str | SolverAlgo | None = None,
        instrument_labels: list[str] | None = None,
        max_iter: int | None = None,
        conv_tol: float | None = None,
        func_tol: float | None = None,
        grad_tol: float | None = None,
        step_tol: float | None = None,
        pre_solver: list[Solver] | None = None,
        verbose: bool = None,
    ): ...

    algorithm: SolverAlgo
    id: str

    conv_tol: float
    func_tol: float
    grad_tol: float
    step_tol: float
    max_iter: int

    result: SolverResult

    pre_solvers: list[Solver]
    pre_solvers_graph: dict[str, list[str]]

    mut_curves: list[CurveMetricsTrait]
    alt_curves: list[CurveMetricsTrait]

    instruments: list[MetricsTrait]
    instruments_all: list[MetricsTrait]
    instrument_labels: list[str]
    instrument_labels_all: list[str]

    vars: list[str]
    vars_all: list[str]

    weights: list[float]
    weights_all: list[float]

    mutation_map: dict[str, str]
    m: int
    m_all: int
    n: int
    n_all: int
    s: list[float]
    s_all: list[float]
    full_rank: bool

    def r(self, ad_order: ADOrderStrInt | None = None) -> list[Number]: ...
    def r_all(self, ad_order: ADOrderStrInt | None = None) -> list[Number]: ...
    def x(self, ad_order: ADOrderStrInt | None = None) -> list[Number]: ...
    def x_all(self, ad_order: ADOrderStrInt | None = None) -> list[Number]: ...
    def g(self, ad_order: ADOrderStrInt | None = None) -> Number: ...
    def state(self) -> int: ...
    def prerequisites(self) -> list[str]: ...
    def __repr__(self) -> str: ...
    def iterate(self, s: list[float]) -> SolverResult: ...
    def reiterate(self) -> SolverResult: ...
    def s_from_other(self, other: Solver, all: bool = False) -> list[float]: ...
    def metrics_eq(self, other: Solver, all: bool = False) -> bool: ...


