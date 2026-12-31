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

from rateslib.instruments.metrics_trait import MetricsTrait
from rateslib.rs import (
    FixedRateLoan,
    FixedRateBond,
    Fee,
    FloatRateLoan,
    FloatRateNote,
    BondFuture,
    Bill,
)

for cls in [
    FixedRateLoan,
    FixedRateBond,
    Fee,
    FloatRateLoan,
    FloatRateNote,
    BondFuture,
    Bill,
]:
    MetricsTrait.register(cls)

__all__ = [
    "Fee",
    "FixedRateLoan",
    "FixedRateBond",
    "FloatRateLoan",
    "FloatRateNote",
    "BondFuture",
    "Bill",
]
