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

    from ...rs.ad import ADOrderStrInt
    from ...rs.fx import CcyStr


class NPVContext(Protocol):
    """
    Calculate the NPV, possibly converted into another base currency.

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
    ad_order: ADOrder | str | int | None
        The AD order in which to return the result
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

    def npv(
        self,
        *,
        rate_curve: CurveMetrics | None = None,
        index_curve: CurveMetrics | None = None,
        disc_curve: CurveMetrics | None = None,
        fx: FXRateMetrics | None = None,
        fx_vol: int | None = None,
        ir_vol: int | None = None,
        ad_order: ADOrderStrInt | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        base: CcyStr | None = None,
    ): ...


class NPVLocal(Protocol):
    """
    Calculate the immediate, NPV in local settlement currency.

    .. warning::

       This method is superceded by :method:`rateslib.v3.trait_protocols.NPVLocal.local_npv`.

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
    ad_order: ADOrder | str | int | None
        The AD order in which to return the result

    Returns
    -------
    CcyValue
    """

    def immediate_local_npv(
        self,
        *,
        rate_curve: CurveMetrics | None = None,
        index_curve: CurveMetrics | None = None,
        disc_curve: CurveMetrics | None = None,
        fx: FXRateMetrics | None = None,
        fx_vol: int | None = None,
        ir_vol: int | None = None,
        ad_order: ADOrderStrInt | None = None,
    ): ...

    """
    Calculate the immediate, NPV in local settlement currency.
    
    .. warning::
    
       This method is superceded by :method:`rateslib.v3.trait_protocols.NPVContext.npv`.
    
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
    ad_order: ADOrder | str | int | None
       The AD order in which to return the result
    settlement: datetime | None
       The optional date to determine if the cashflow is ex-dividend or not.
    forward: datetime | None
       The optional date to project the immediate NPV value to using the ``disc_curve``.
       If not given assumes the immediate date.
    
    Returns
    -------
    CcyValue
    """

    def local_npv(
        self,
        *,
        rate_curve: CurveMetrics | None = None,
        index_curve: CurveMetrics | None = None,
        disc_curve: CurveMetrics | None = None,
        fx: FXRateMetrics | None = None,
        fx_vol: int | None = None,
        ir_vol: int | None = None,
        ad_order: ADOrderStrInt | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
    ): ...
