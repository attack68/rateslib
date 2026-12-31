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

from rateslib.fx.fx_rate_metrics_trait import FXRateMetricsTrait
from rateslib.rs import (
    FXAggregator,
    FXForwards,
    FXRates,
    FXRate,
    FXPair,
    Ccy,
    CcyValue,
    forward_fx,
)

for cls in [FXRates, FXForwards, FXAggregator]:
    FXRateMetricsTrait.register(cls)

__all__ = [
    "FXRateMetricsTrait",
    "Ccy",
    "CcyValue",
    "FXPair",
    "FXRate",
    "FXRates",
    "FXForwards",
    "FXAggregator",
    "forward_fx",
]
