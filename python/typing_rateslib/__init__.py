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

from datetime import datetime
from typing import TypeAlias, Union

from rateslib.ad import Dual, Dual2, Variable, ADOrder
from rateslib.scheduling import Cal, UnionCal, NamedCal
from rateslib.fx import Ccy

Number: TypeAlias = Union[Dual, Dual2, Variable, float]
ADOrderStrInt: TypeAlias = Union[str, int, ADOrder]

Calendar: TypeAlias = Union[Cal, UnionCal, NamedCal]

CcyStr: TypeAlias = Union[Ccy, str]

CashflowElement: TypeAlias = Union[str, float, datetime, None]

__all__ = [
    "ADOrderStrInt",
    "Calendar",
    "CashflowElement",
    "CcyStr",
    "Number",
]
