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

from typing import Union, TypeAlias
from datetime import datetime
import numpy as np

from .ad import Number
from .enums import IndexMethod
from .defaults import FXIndex, FloatRateIndexStr
from .fx import FXPair

from ..v3.trait_protocols import CurveMetrics, FXRateMetrics

FixingValue: TypeAlias = Union[Number, str]

class FixingLookup:
    value: Number | None
    identifier: str | None
    date: datetime
    def interned_id(self) -> int: ...
    def reset(self) -> Number | None: ...

class IndexFixing(FixingLookup):
    index_lag: int = ...
    index_method: IndexMethod = ...
    def __init__(
        self,
        *,
        index_lag=int,
        index_method=IndexMethod | str,
        date: datetime,
        value: Number | None,
        identifier: str | None,
    ): ...
    def value_or_forecast(
        self, index_curve: CurveMetrics | None = None, ad_order: int | str | None = None
    ) -> Number: ...

class FXFixingMajor(FixingLookup):
    publication: datetime
    delivery: datetime
    pair: FXPair

    def __init__(
        self,
        fx_index: FXIndex | str,
        *,
        publication: datetime | None = None,
        delivery: datetime | None = None,
        value: Number | None = None,
        identifier: str | None = None,
    ): ...
    def value_or_forecast(
        self, fx: FXRateMetrics | None = None, ad_order: int | str | None = None
    ) -> Number: ...

class FXFixing(FixingLookup):
    publication: datetime
    delivery: datetime
    majors: list[FXFixingMajor]

    def __init__(
        self,
        fx_index: FXIndex | str,
        *,
        publication: datetime | None = None,
        delivery: datetime | None = None,
        value: Number | None = None,
        identifier: str | None = None,
    ): ...
    def value_or_forecast(
        self, fx: FXRateMetrics | None = None, ad_order: int | str | None = None
    ) -> Number: ...

class RateTenorFixing(FixingLookup):
    def __init__(
        self,
        rate_index: FloatRateIndexStr,
        accrual_start: datetime,
        *,
        value: Number | None = None,
        indentifier: str | None = None,
    ): ...
    def accrual_start(self) -> datetime: ...
    def accrual_end(self) -> datetime: ...
    def value_or_forecast(
        self,
        rate_curve: CurveMetrics | None = None,
        ad_order: int | str | None = None,
    ) -> Number: ...
