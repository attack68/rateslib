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


# NOTE: CurveMetricsTrait must be manually registered to pyo3 pyclass structures that implement `CurveMetrics`
class CurveMetricsTrait(abc.ABC):
    """
    Indicator class for the Rust `CurveMetrics` trait.

    :rust:`pricing module <pricing_models/curves/traits>`

    This class provides no methods directly and only serves as a flag to allow Python `isinstance`
    checks for all constructed classes which implement the Rust `CurveMetrics` trait.

    .. rubric:: Examples

    .. ipython:: python
       :suppress:

       from rateslib.curves import Curve, CurveMetricsTrait
       from datetime import datetime as dt

    .. ipython:: python

       curve = Curve({dt(2000, 1, 1): 1.0, dt(2001, 1, 1): 0.98})
       isinstance(curve, CurveMetricsTrait)  # True

    This class can be registered to custom, user defined *curve* classes in the following way:

    .. code-block:: python

       CurveMetricsTrait.register(UserClass)
       isinstance(UserClass, CurveMetricsTrait)  # True

    """

    pass


__all__ = ["CurveMetricsTrait"]
