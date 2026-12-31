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


class StateHash(Protocol):
    """
    Provides a customised hash generation of objects for the purpose of evaluating mutated states.

    For more information see :rust:`Trait StateHash <parameters_and_interpolation/trait.StateHash.html>`.
    """

    def hhash(self) -> int:
        """Compute the hash of the instance."""
        ...

    def deep_hhash(self) -> int:
        """
        Compute the deep hash of the instance.

        This may be used by composite objects to access lowest object level hashing.
        """
        ...
