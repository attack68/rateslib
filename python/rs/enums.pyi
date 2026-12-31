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

from datetime import datetime
from typing import Union, TypeAlias

from .ad import Number
from .scheduling import Tenor

SpreadCompoundMethodStr: TypeAlias = Union[SpreadCompoundMethod, str]
FloatFixingMethodStr: TypeAlias = Union[FloatFixingMethod, str]
AccrualMethodStr: TypeAlias = Union[AccrualMethod, str]
IndexMethodStr: TypeAlias = Union[IndexMethod, str]
SolverAlgoStr: TypeAlias = Union[SolverAlgo, str]

AccrualMethodStr = Union[AccrualMethod, str]

class AccrualMethod:
    LinearDays: AccrualMethod
    LinearDaysLongSplit: AccrualMethod
    ThirtyE360Backwards: AccrualMethod
    ThirtyU360Forwards: AccrualMethod
    Act365F1yStub: AccrualMethod

    def to_json(self) -> str: ...
    def fraction(
        self,
        settlement: datetime,
        accrual_start: datetime,
        accrual_end: datetime,
        stub: bool,
        tenor: Tenor | str,
        termination: datetime,
        dcf: float,
    ) -> float: ...

class Amortization:
    class Zero(Amortization): ...

    class ConstantPeriod(Amortization):
        param: Number
        def __init__(self, param: Number) -> None: ...

    class ToNil(Amortization): ...

    class PercentNotional(Amortization):
        def __init__(self, param: float): ...

    class Custom(Amortization):
        def __init__(self, param: list[float]): ...

    def to_json(self) -> str: ...

class _MethodParam:
    def method_param(self) -> int: ...

class FloatFixingMethod(_MethodParam):
    class RFRPaymentDelay(FloatFixingMethod): ...

    class RFRObservationShift(FloatFixingMethod):
        param: int
        def __init__(self, param: int) -> None: ...

    class RFRLockout(FloatFixingMethod):
        param: int
        def __init__(self, param: int) -> None: ...

    class RFRLookback(FloatFixingMethod):
        param: int
        def __init__(self, param: int) -> None: ...

    class RFRPaymentDelayAverage(FloatFixingMethod): ...

    class RFRObservationShiftAverage(FloatFixingMethod):
        param: int
        def __init__(self, param: int) -> None: ...

    class RFRLockoutAverage(FloatFixingMethod):
        param: int
        def __init__(self, param: int) -> None: ...

    class RFRLookbackAverage(FloatFixingMethod):
        param: int
        def __init__(self, param: int) -> None: ...

    class IBOR(FloatFixingMethod):
        param: int
        def __init__(self, param: int) -> None: ...

    def to_json(self) -> str: ...

class _Shift:
    def shift(self) -> int: ...

class IROptionMetric(_Shift):
    class NormalVol(IROptionMetric): ...
    class PercentNotional(IROptionMetric): ...
    class Premium(IROptionMetric): ...

    class BlackVolShift(IROptionMetric):
        param: int
        def __init__(self, param: int) -> None: ...

    def to_json(self) -> str: ...

class FXOptionMetric:
    Pips: FXOptionMetric
    Percent: FXOptionMetric

class SwaptionSettlementMethod:
    Physical: SwaptionSettlementMethod
    CashParTenor: SwaptionSettlementMethod
    CashCollateralized: SwaptionSettlementMethod

class SpreadCompoundMethod:
    NoneSimple: SpreadCompoundMethod
    ISDACompounding: SpreadCompoundMethod
    ISDAFlatCompounding: SpreadCompoundMethod

class RiskMetric:
    Risk: RiskMetric
    Duration: RiskMetric
    Modified: RiskMetric
    Convexity: RiskMetric

class LegIndexBase:
    Initial: LegIndexBase
    PeriodOnPeriod: LegIndexBase

class SolverStatus:
    SuccessClosedForm: SolverStatus
    SuccessConvTol: SolverStatus
    SuccessFuncTol: SolverStatus
    SuccessGradTol: SolverStatus
    SuccessStepTol: SolverStatus
    FailureMaxIter: SolverStatus
    FailureInternal: SolverStatus

class OptionPricingModel:
    Black76: OptionPricingModel
    Bachelier: OptionPricingModel

class IndexMethod:
    Daily: IndexMethod
    Monthly: IndexMethod
    Curve: IndexMethod

class FXDeltaMethod:
    Forward: FXDeltaMethod
    Spot: FXDeltaMethod
    ForwardPremiumAdjusted: FXDeltaMethod
    SpotPremiumAdjusted: FXDeltaMethod

class LegMtm:
    Initial: LegMtm
    XCS: LegMtm
    Payment: LegMtm

class SolverAlgo:
    class GradientDescent(SolverAlgo): ...

    class GaussNewton(SolverAlgo):
        param: Number
        def __init__(self, param: Number) -> None: ...

    class LevenbergMarquardt(SolverAlgo):
        ini_lambda: int
        success_factor: float
        failure_factor: float
        def __init__(
            self, ini_lambda: int, success_factor: float, failure_factor: float
        ) -> None: ...

    def to_json(self) -> str: ...

class CurveType:
    DFs: CurveType
    Values: CurveType

class LocalInterpolation:
    LogLinear: LocalInterpolation
    Linear: LocalInterpolation
    LinearZeroRate: LocalInterpolation
    FlatForward: LocalInterpolation
    FlatBackward: LocalInterpolation
    LinearIndex: LocalInterpolation

class PPSplineEndpoint:
    Natural: PPSplineEndpoint
    NotAKnot: PPSplineEndpoint
    Value: PPSplineEndpoint

class Transform:
    Identity: Transform
    Logarithmic: Transform

class YtmV1:
    Compounding: YtmV1
    Simple: YtmV1
    SimpleAct365F: YtmV1
    SimpleLongStubCompounding: YtmV1
    CompoundingFinalSimple: YtmV1
    CompoundingFinalSimpleAct365F: YtmV1
    SimplePayAdjust: YtmV1
    CompoundingPayAdjust: YtmV1
    CompoundingFinalSimplePayAdjust: YtmV1

class YtmV2:
    Regular: YtmV2
    Annual: YtmV2
    AnnualPayAdjust: YtmV2

class YtmV3:
    Compounding: YtmV3
    Simple: YtmV3
    SimplePayAdjust: YtmV3
    CompoundingPayAdjust: YtmV3
    SimpleThirtyE360: YtmV3

class YtmC:
    Cashflow: YtmC
    FullCoupon: YtmC
