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

from .scheduling import (
    Schedule,
    Convention,
)
from .instruments import Accrual
from .fx import Ccy
from ..trait_protocols import FXRateMetrics
from .ad import ADOrder, Number

class Spread:
    def spread(
        self,
        value_change: CcyValue,
        *,
        rate_curve: CurveMetrics | None = None,
        disc_curve: CurveMetrics | None = None,
        index_curve: CurveMetrics | None = None,
        fx: FXRateMetrics | None = None,
        fx_vol: None = None,
        ir_vol: None = None,
        ad_order: ADOrder | str | int | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        base: Ccy | str | None = None,
    ) -> Number: ...

class FixedLeg(Accrual, Spread):
    fixed_periods: list[FixedPeriod]
    notional_exchanges: list[Cashflow]
    mtm_exchanges: list[MtmCashflow]
    def __init__(
        self,
        schedule: Schedule,
        *,
        convention: Convention | str | None = None,
    ): ...

class ZeroFloatLeg(Spread):
    zero_float_periods: list[ZeroFloatPeriod]
    notional_exchanges: list[Cashflow]

    def __init__(
        self,
        schedule: Schedule,
        *,
        convention: Convention | str | None = None,
    ): ...
