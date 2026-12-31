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


class LocalCcy(Protocol):
    """
    Define the local settlement currency for the object.

    For more information see :rust:`Trait LocalCcy <legs/traits/trait.LocalCcy.html>`.
    """

    @property
    def local_settlement_currency(self) -> Ccy:
        """
        Return the local settlement currency for the object.
        """
        raise RuntimeError(
            "LocalCcy Protocol requires an implementation of `local_settlement_currency`."
        )
