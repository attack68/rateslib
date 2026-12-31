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

import abc


# NOTE: FXRateMetricsTrait must be manually registered to pyo3 pyclass structures that implement `FXRateMetrics`
class FXRateMetricsTrait(abc.ABC):
    """
    Indicator class for the Rust `FXRateMetrics` trait.

    :rust:`pricing module <pricing_models/fx/traits>`

    This class provides no methods directly and only serves as a flag to allow Python `isinstance`
    checks for all constructed classes which implement the Rust `CurveMetrics` trait.

    .. rubric:: Examples

    .. ipython:: python
       :suppress:

       from rateslib.fx import FXRates, FXRateMetricsTrait
       from datetime import datetime as dt

    .. ipython:: python

       fxr = FXRates({"eurusd": 1.0}, dt(2001, 1, 1))
       isinstance(fxr, FXRateMetricsTrait)  # True

    This class can be registered to custom, user defined *curve* classes in the following way:

    .. code-block:: python

       FXRateMetricsTrait.register(UserClass)
       isinstance(UserClass, FXRateMetricsTrait)  # True

    """

    pass


__all__ = ["FXRateMetricsTrait"]
