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

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from datetime import datetime

    from .curve_metrics import CurveMetrics
    from .fx_rate_metrics import FXRateMetrics

    from ...rs.fx import CcyStr


class CashflowsContext(Protocol):
    """
    Return aggregated cashflow data for the *period*.

    .. warning::

       This method is a convenience method to provide a visual representation
       of all associated calculation data. Calling this method to extract
       certain values should be avoided. It is more efficient to source
       relevant parameters or calculations from object attributes or other
       methods directly.

    Parameters
    ----------
    rate_curve: CurveMetrics | None
        The curve for forecasting values in *periods* that require it.
    index_curve: CurveMetrics | None
        The curve for forecasting index values in *periods* that require it.
    disc_curve: CurveMetrics | None
        The curve for discounting cashflows expressed in the settlement currency.
    fx: FXRateMetrics | None
        The object for determining FX rates.
    fx_vol: FXVolMetrics | None
        The object for determining FX volatility values, if required.
    ir_vol: IRVolMetrics | None
        The object for determining IR volatility values, if required.
    settlement: datetime | None
       The optional date to determine if the cashflow is ex-dividend or not.
    forward: datetime | None
       The optional date to project the immediate NPV value to using the ``disc_curve``.
       If not given assumes the immediate date.
    base: Ccy | str | None
        The optional base currency to convert values into. If given, requires
        an ``fx`` argument.

    Returns
    -------
    CcyValue
    """

    def cashflows(
        self,
        *,
        rate_curve: CurveMetrics | None = None,
        index_curve: CurveMetrics | None = None,
        disc_curve: CurveMetrics | None = None,
        fx: FXRateMetrics | None = None,
        fx_vol: int | None = None,
        ir_vol: int | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        base: CcyStr | None = None,
    ): ...
