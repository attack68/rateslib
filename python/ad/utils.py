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

from rateslib.rs import Dual, Dual2, Variable


def _abs_float(val: float | Dual | Dual2 | Variable) -> float:
    """Overload the abs() builtin to return the abs of the real component only"""
    if isinstance(val, Dual | Dual2 | Variable):
        return abs(val.real)
    else:
        return abs(val)
