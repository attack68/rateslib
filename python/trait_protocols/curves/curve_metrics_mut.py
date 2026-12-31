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

from rateslib.trait_protocols.curves.curve_metrics import CurveMetrics


class CurveMetricsMut(CurveMetrics, Protocol):
    """
    CurveMetricsMut protocol to allow a user defined *curve* to be calibrated by a
    :class:`~rateslib.solver.Solver`.

    For more info see :rust:`CurveMetricsMut Trait <pricing_models/curves/traits/trait.CurveMetricsMut.html>`.
    """

    def set_values_mut(self, values: list[float]) -> None: ...
    def get_values(self) -> list[float]: ...
    def get_vars(self) -> list[str]: ...
    def offset(self) -> int: ...
    def n(self) -> int: ...
