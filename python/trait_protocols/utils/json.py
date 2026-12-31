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

from typing import Protocol, Self


class JSON(Protocol):
    """
    Serialize objects to JSON format.

    Returns
    -------
    str
    """

    def to_json(self) -> str: ...

    """
    Deserialize objects from JSON format.
    
    Parameters
    ----------
    json: str
        The JSON string representation to deserialize.
    
    Returns
    -------
    Self
    """

    @classmethod
    def from_json(cls, json: str) -> Self: ...
