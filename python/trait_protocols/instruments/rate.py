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
    from rateslib.enums import RateMetric
    from datetime import datetime
    from rateslib.typing_rateslib import CcyStr, ADOrderStrInt, RateMetricStr


class Rate(Protocol):
    """
    Provide some rate calculation associating an instrument with pricing models.

    For more information see :rust:`Trait Rate <instruments/traits/trait.Rate.html>`.
    """

    def rate(
        self,
        solver: Solver | None = None,
        curves: int | None = None,
        fx: FXRateMetricsTrait | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        base: CcyStr | None = None,
        ad_order: ADOrderStrInt | None = None,
        metric: RateMetricStr | None = None,
    ) -> CcyValue:
        """
        Calculate a specific rate metric of the instrument associating it with pricing models.
        """
        raise RuntimeError(
            "Rate Protocol on a user defined object requires an implementation of `rate`."
        )

    @property
    def default_metric(self) -> RateMetric:
        """
        The default :class:`~rateslib.enums.RateMetric` associated with this instrument.
        """
        return None  # defaults to the Rust RateMetric default if not overloaded.

    @property
    def metric(self) -> RateMetric | None:
        """
        The :class:`~rateslib.enums.RateMetric` associated with the instrument at
        initialization.
        """
        return None
