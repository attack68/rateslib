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

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rateslib.fx import Ccy
    from rateslib.fx import FXRateMetricsTrait, CcyValue
    from rateslib.solver import Solver
    from datetime import datetime
    from rateslib.typing_rateslib import CcyStr, ADOrderStrInt


class NPV(Protocol):
    """
    Provide finacial valuation for an object

    For more information see :rust:`Trait NPV <instruments/traits/trait.NPV.html>`.
    """

    def npv(
        self,
        solver: Solver | None = None,
        curves: int | None = None,
        fx: FXRateMetricsTrait | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        base: CcyStr | None = None,
        ad_order: ADOrderStrInt | None = None,
    ) -> CcyValue:
        """
        Return the aggregated NPV of the object, in a single currency.
        """
        raise RuntimeError(
            "NPV Protocol on a user defined object requires an implementation of `npv`."
        )

    def npvs(
        self,
        solver: Solver | None = None,
        curves: int | None = None,
        fx: FXRateMetricsTrait | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        ad_order: ADOrderStrInt | None = None,
    ) -> dict[Ccy, CcyValue]:
        """
        Return the NPV of the object, aggregated by local currencies of all legs or sub instruments.
        """
        raise RuntimeError(
            "NPV Protocol on a user defined object requires an implementation of `npvs`."
        )
