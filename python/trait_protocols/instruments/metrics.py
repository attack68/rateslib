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

from rateslib.trait_protocols.instruments.pricing_contexts import PricingContexts
from rateslib.trait_protocols.instruments.solver_sensitivities import SolverSensitivities
from rateslib.trait_protocols.utils.name import Name
from rateslib.trait_protocols.instruments.local_ccy import LocalCcy
from rateslib.trait_protocols.instruments.solver_sensitivities import SolverSensitivities
from rateslib.trait_protocols.instruments.cashflows import Cashflows
from rateslib.trait_protocols.instruments.rate import Rate

if TYPE_CHECKING:
    pass


class Metrics(
    Cashflows,
    LocalCcy,
    Name,
    PricingContexts,
    Rate,
    SolverSensitivities,
    Protocol,
):
    """Protocol aggregator for all of the necessary protocols implemented by any *instrument*."""

    ...
