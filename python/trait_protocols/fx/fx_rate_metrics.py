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

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ...rs.ad import Number, ADOrderStrInt
    from ...rs.fx import CcyStr, Ccy, FXRate3, FXPair3


class FXRateMetrics(Protocol):
    def id(self) -> str: ...
    def majors(self) -> list[FXRate3]: ...
    def crossable_currencies(self) -> set[Ccy]: ...
    def vars(self) -> list[str]: ...
    def settlement(self) -> datetime: ...
    def rate(
        self,
        fx_pair: FXPair3,
        settlement: datetime | None = None,
        ad_order: ADOrderStrInt | None = None,
    ) -> FXRate3: ...
    def convert(
        self,
        quantity: Number,
        base: CcyStr,
        foreign: CcyStr,
        settlement: datetime | None = None,
        ad_order: ADOrderStrInt | None = None,
    ) -> Number: ...
    def convert_positions(
        self,
        positions: dict[CcyStr, Number],
        base: CcyStr,
        settlement: datetime | None = None,
        ad_order: ADOrderStrInt | None = None,
    ) -> Number: ...
    def positions(
        self, value: Number, base: CcyStr, settlement: datetime | None = None
    ) -> dict[Ccy, Number]: ...
