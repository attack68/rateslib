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

from rateslib.rs import FloatRateParams, IndexParams

from .ad import Number, ADOrderStrInt
from .fixings import FixingValue, FXFixing
from .fx import Ccy, FXPair, CcyStr, FXPairStr
from .defaults import FXIndex, FloatRateSeriesStr
from .instruments import Accrual
from .scheduling import FrequencyStr, ConventionStr, CalendarStr, AdjusterStr
from .enums import SpreadCompoundMethodStr, FloatFixingMethodStr, AccrualMethodStr, IndexMethodStr

from ..v3.trait_protocols import (
    CurveMetrics,
    NPVContext,
    FXRateMetrics,
    NPVLocal,
    CashflowsContext,
    JSON,
)

# Protocols

class SettlementParams:
    payment: datetime
    currency: Ccy
    notional_currency: Ccy
    notional: Number
    ex_dividend: datetime

    def __init__(
        self,
        payment: datetime,
        notional: Number | None = None,
        currency: Ccy | str | None = None,
        notional_currency: Ccy | str | None = None,
        ex_dividend: datetime | None = None,
    ): ...

class NonDeliverableParams:
    currency: Ccy
    reference_currency: Ccy
    fx_fixing: FXFixing
    pair: FXPair
    publication: datetime
    delivery: datetime

    def conversion_rate(self, fx: FXRateMetrics) -> Number: ...
    def __init__(
        self,
        currency: Ccy | str,
        fx_index: FXIndex | str,
        delivery: datetime,
        fx_fixings: FixingValue | None,
    ): ...

class FixedPeriod(NPVContext, NPVLocal, CashflowsContext, Accrual, JSON):
    settlement_params: SettlementParams
    non_deliverable_params: NonDeliverableParams | None

    def __init__(*args, **kwargs): ...

class FloatPeriod(NPVContext, NPVLocal, CashflowsContext, Accrual, JSON):
    settlement_params: SettlementParams
    non_deliverable_params: NonDeliverableParams | None
    float_rate_params: FloatRateParams
    index_params: IndexParams | None

    def __init__(
        self,
        *,
        # rate
        spread_compound_method: SpreadCompoundMethodStr | None = None,
        float_spread: Number | None = None,
        rate_frequency: FrequencyStr | None = None,
        rate_series: FloatRateSeriesStr | None = None,
        fixing_method: FloatFixingMethodStr | None = None,
        rate_fixings: FixingValue | None = None,
        # settlement
        payment: datetime,
        notional: Number | None = None,
        currency: CcyStr | None = None,
        ex_dividend: datetime | None = None,
        # scheduling
        start: datetime,
        end: datetime,
        frequency: FrequencyStr,
        convention: ConventionStr | None = None,
        termination: datetime | None = None,
        stub: bool | None = None,
        calendar: CalendarStr | None = None,
        adjuster: AdjusterStr | None = None,
        accrual_method: AccrualMethodStr | None = None,
        # non-deliverable
        pair: FXPairStr | None = None,
        fx_fixings: FixingValue | None = None,
        delivery: datetime | None = None,
        # indexation
        index_base: FixingValue | None = None,
        index_lag: int | None = None,
        index_method: IndexMethodStr | None = None,
        index_fixings: FixingValue | None = None,
        index_only: bool | None = None,
        index_base_date: datetime | None = None,
        index_reference_date: datetime | None = None,
    ): ...
    def rate(
        self, rate_curve: CurveMetrics | None = None, ad_order: ADOrderStrInt | None = None
    ) -> Number: ...
    def rate_or_none(self, ad_order: ADOrderStrInt | None) -> Number | None: ...
