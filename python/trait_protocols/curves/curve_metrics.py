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

from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from rateslib.trait_protocols.utils.state_hash import StateHash
from rateslib.trait_protocols.utils.model_prerequisites import ModelPrerequisites

if TYPE_CHECKING:
    from rateslib.ad import ADOrder, Variable
    from rateslib.scheduling import Adjuster, Convention
    from rateslib.enums import CurveType
    from rateslib.curves import CurveMeta
    from rateslib.typing_rateslib import Number, Calendar


class CurveMetrics(ModelPrerequisites, StateHash, Protocol):
    """
    CurveMetrics protocol to build a user defined *curve* as a pricing model.

    For more info see :rust:`CurveMetrics Trait <pricing_models/curves/traits/trait.CurveMetrics.html>`.
    """

    def initial(self) -> datetime:
        """Return the initial date of the curve."""
        ...

    def last(self) -> datetime:
        """Return the last date of the curve, as defined by its parameters."""
        ...

    def curve_type(self) -> CurveType:
        """Return the :class:`~rateslib.enums.CurveType` utilised by this curve."""
        ...

    def meta_clone(self) -> CurveMeta: ...
    def id(self) -> str: ...
    def offset(self) -> int: ...

    # the following methods / attributes may be derived by the UserCurve
    def df(self, key: datetime, ad_order: int | str | ADOrder = None) -> Number: ...
    def simple_rate(
        self,
        effective: datetime,
        termination: datetime | None = None,
        ad_order: int | str | ADOrder = None,
    ) -> Number: ...
    def index_base(self) -> float | Variable | None: ...
    def index_lag(self) -> int | None: ...

    calendar: Calendar | None = ...
    convention: Convention | None = ...
    modifier: Adjuster | None = ...
    index_lag: int | None = ...
