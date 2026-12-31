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
    from rateslib.curves import CurvesContext


class PricingContexts(Protocol):
    """
    Methods to define the curves pricing context for the object.

    For more information see :rust:`Trait PricingContexts <instruments/traits/trait.PricingContexts.html>`.
    """

    def curves(self) -> CurvesContext | None:
        """
        Return the :class:`~rateslib.curves.CurvesContext` if set at initialization.
        """
        raise RuntimeError("PricingContexts Protocol requires an implementation of `curves`.")
