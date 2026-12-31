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

from typing import Protocol


class Name(Protocol):
    """
    Defines a string representation for the object type.

    For more information see :rust:`Trait Name <type_conversion/trait.Name.html>`.
    """

    @property
    def name(self) -> str:
        """Return an identifiable name for the object."""
        ...
