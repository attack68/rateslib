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

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rateslib.typing_rateslib import (
        Arr2dF64,
    )

# /ad

from .ad import Dual as Dual
from .ad import Dual2 as Dual2
from .ad import Variable as Variable
from .ad import ADOrder as ADOrder
from .ad import ift_1dim as ift_1dim
from .ad import newton_1dim as newton_1dim
from .ad import SolverResult as SolverResult

# / fixings

from .fixings import IndexFixing as IndexFixing
from .fixings import FXFixing as FXFixing
from .fixings import FXFixingMajor as FXFixingMajor
from .fixings import RateTenorFixing as RateTenorFixing

# /defaults

from .defaults import DefaultManager as DefaultManager
from .defaults import FixingsManager as FixingsManager
from .defaults import CalendarManager as CalendarManager
from .defaults import SpecManager as SpecManager
from .defaults import IndexManager as IndexManager

from .defaults import FloatRateSeries as FloatRateSeries
from .defaults import FloatRateIndex as FloatRateIndex
from .defaults import FXIndex as FXIndex
from .defaults import IRSSeries as IRSSeries

# /enums

from .enums import FloatFixingMethod as FloatFixingMethod
from .enums import IROptionMetric as IROptionMetric
from .enums import FXOptionMetric as FXOptionMetric
from .enums import SwaptionSettlementMethod as SwapSettlementMethod
from .enums import SpreadCompoundMethod as SpreadCompoundMethod
from .enums import LegIndexBase as LegIndexBase
from .enums import OptionPricingModel as OptionPricingModel
from .enums import IndexMethod as IndexMethod
from .enums import LegMtm as LegMtm
from .enums import FXDeltaMethod as FXDeltaMethod
from .enums import CurveType as _CurveType
from .enums import LocalInterpolation as LocalInterpolation
from .enums import PPSplineEndpoint as PPSplineEndpoint
from .enums import Transform as Transform
from .enums import AccrualMethod as AccrualMethod
from .enums import SolverStatus as SolverStatus

# /licence

from .licence import LicenceManager

# /scheduling

from .scheduling import Imm as Imm
from .scheduling import Frequency as Frequency
from .scheduling import _FreqType as _FreqType
from .scheduling import StubInference as StubInference
from .scheduling import Schedule as Schedule
from .scheduling import Convention as Convention
from .scheduling import RollDay as RollDay
from .scheduling import Adjuster as Adjuster
from .scheduling import Cal as Cal
from .scheduling import UnionCal as UnionCal
from .scheduling import NamedCal as NamedCal
from .scheduling import Tenor as Tenor
from .scheduling import dcf as dcf
from .scheduling import add_tenor as add_tenor
from .scheduling import Calendar as Calendar

# /fx

from .fx import Ccy as Ccy
from .fx import CcyValue as CcyValue
from .fx import FXPair as FXPair
from .fx import FXPair as FXPair3
from .fx import FXRate as FXRate
from .fx import FXRate as FXRate3
from .fx import FXRates as FXRates
from .fx import FXRates as FXRates3
from .fx import FXForwards as FXForwards

# /splines

class PPSplineF64:
    n: int = ...
    k: int = ...
    t: list[float] = ...
    c: list[float] | None = ...
    def __init__(self, k: int, t: list[float], c: list[float] | None) -> None: ...
    def csolve(
        self, tau: list[float], y: list[float], left_n: int, right_n: int, allow_lsq: bool
    ) -> None: ...
    def ppev_single(self, x: Number) -> Number: ...
    def ppev_single_f64(self, x: float) -> float: ...
    def ppev_single_dual(self, x: Dual) -> Dual: ...
    def ppev_single_dual2(self, x: Dual2) -> Dual2: ...
    def ppev(self, x: list[float]) -> list[float]: ...
    def ppdnev_single(self, x: Number, m: int) -> Number: ...
    def ppdnev_single_f64(self, x: float, m: int) -> Number: ...
    def ppdnev_single_dual(self, x: Dual, m: int) -> Dual: ...
    def ppdnev_single_dual2(self, x: Dual2, m: int) -> Dual2: ...
    def ppdnev(self, x: list[float], m: int) -> list[float]: ...
    def bsplev(self, x: list[float], i: int) -> list[float]: ...
    def bspldnev(self, x: list[float], i: int, m: int) -> list[float]: ...
    def bsplmatrix(self, tau: list[float], left_n: int, right_n: int) -> Arr2dF64: ...
    def __eq__(self, other: PPSplineF64) -> bool: ...  # type: ignore[override]
    def __copy__(self) -> PPSplineF64: ...
    def to_json(self) -> str: ...

class PPSplineDual:
    n: int = ...
    k: int = ...
    t: list[float] = ...
    c: list[Dual] | None = ...
    def __init__(self, k: int, t: list[float], c: list[Dual] | None) -> None: ...
    def csolve(
        self, tau: list[float], y: list[Dual], left_n: int, right_n: int, allow_lsq: bool
    ) -> None: ...
    def ppev_single(self, x: Number) -> Number: ...
    # def ppev_single_dual(self, x: Number) -> Dual: ...
    # def ppev_single_dual2(self, x: Number) -> Dual2: ...
    def ppev(self, x: list[float]) -> list[Dual]: ...
    def ppdnev_single(self, x: Number, m: int) -> Number: ...
    # def ppdnev_single_dual(self, x: Number, m: int) -> Dual: ...
    # def ppdnev_single_dual2(self, x: Number, m: int) -> Dual2: ...
    def ppdnev(self, x: list[float], m: int) -> list[Dual]: ...
    def bsplev(self, x: list[float], i: int) -> list[Dual]: ...
    def bspldnev(self, x: list[float], i: int, m: int) -> list[Dual]: ...
    def bsplmatrix(self, tau: list[float], left_n: int, right_n: int) -> Arr2dF64: ...
    def __eq__(self, other: PPSplineDual) -> bool: ...  # type: ignore[override]
    def __copy__(self) -> PPSplineDual: ...
    def to_json(self) -> str: ...

class PPSplineDual2:
    n: int = ...
    k: int = ...
    t: list[float] = ...
    c: list[Dual2] | None = ...
    def __init__(self, k: int, t: list[float], c: list[Dual2] | None) -> None: ...
    def csolve(
        self, tau: list[float], y: list[Dual2], left_n: int, right_n: int, allow_lsq: bool
    ) -> None: ...
    def ppev_single(self, x: Number) -> Number: ...
    # def ppev_single_dual(self, x: Number) -> Dual: ...
    # def ppev_single_dual2(self, x: Number) -> Dual2: ...
    def ppev(self, x: list[float]) -> list[Dual2]: ...
    def ppdnev_single(self, x: Number, m: int) -> Number: ...
    # def ppdnev_single_dual(self, x: Number, m: int) -> Dual: ...
    # def ppdnev_single_dual2(self, x: Number, m: int) -> Dual2: ...
    def ppdnev(self, x: list[float], m: int) -> list[Dual2]: ...
    def bsplev(self, x: list[float], i: int) -> list[Dual2]: ...
    def bspldnev(self, x: list[float], i: int, m: int) -> list[Dual2]: ...
    def bsplmatrix(self, tau: list[float], left_n: int, right_n: int) -> Arr2dF64: ...
    def __eq__(self, other: PPSplineDual2) -> bool: ...  # type: ignore[override]
    def __copy__(self) -> PPSplineDual2: ...
    def to_json(self) -> str: ...

def bsplev_single(x: float, i: int, k: int, t: list[float], org_k: int | None) -> float: ...
def bspldnev_single(
    x: float, i: int, k: int, t: list[float], m: int, org_k: int | None
) -> float: ...
def from_json(json: str) -> Any: ...

# /curves

from .curves import Curve as Curve
from .curves import TenorsCurve as TenorsCurve
from .curves import CompositeCurve as CompositeCurve
from .curves import ProxyCurve as ProxyCurve

from .curves import MixedInterpolator as MixedInterpolator
from .curves import OrderedLocalInterpolator as OrderedLocalInterpolator
from .curves import SplineInterpolator as SplineInterpolator

def _get_convention_str(convention: Convention) -> str: ...
def _get_modifier_str(modifier: Modifier) -> str: ...
def index_left_f64(list_input: list[float], value: float) -> int: ...
def _sabr_x0(
    k: Number,
    f: Number,
    t: Number,
    a: Number,
    b: Number,
    p: Number,
    v: Number,
    derivative: int = 0,
) -> tuple[Number, Number | None]: ...
def _sabr_x1(
    k: Number,
    f: Number,
    t: Number,
    a: Number,
    b: Number,
    p: Number,
    v: Number,
    derivative: int = 0,
) -> tuple[Number, Number | None]: ...
def _sabr_x2(
    k: Number,
    f: Number,
    t: Number,
    a: Number,
    b: Number,
    p: Number,
    v: Number,
    derivative: int = 0,
) -> tuple[Number, Number | None]: ...

# periods

from .periods import FixedPeriod as FixedPeriod
from .periods import FloatPeriod as FloatPeriod

# legs

from .legs import FixedLeg as FixedLeg
