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
    from rateslib.fx import FXRateMetricsTrait
    from rateslib.solver import Solver
    from datetime import datetime
    from rateslib.typing_rateslib import CcyStr, ADOrderStrInt, CashflowElement


class Cashflows(Protocol):
    """
    Determine and tabulate the cashflows of the object.

    For more information see :rust:`Trait Cashflows <instruments/traits/trait.Cashflows.html>`.
    """

    def cashflows(
        self,
        solver: Solver | None = None,
        curves: int | None = None,
        fx: FXRateMetricsTrait | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        base: CcyStr | None = None,
        ad_order: ADOrderStrInt | None = None,
    ) -> dict[str, dict[str, CashflowElement]]:
        """
        Calculate the aggregated cashflows of the object.
        """
        raise RuntimeError("Cashflows Protocol requires an implementation of `cashflows`.")
