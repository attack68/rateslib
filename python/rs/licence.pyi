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
import datetime

class LicenceManager:
    expiry: datetime | None
    path: str

    def __init__(self) -> None: ...
    def add_licence(self, licence_text: str) -> None: ...
    def pop_licence(self) -> str: ...
    def licensed(self) -> bool: ...
