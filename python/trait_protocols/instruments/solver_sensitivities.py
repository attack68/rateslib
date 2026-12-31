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

from rateslib.ad import ADOrder
from rateslib.trait_protocols.instruments.npv import NPV

if TYPE_CHECKING:
    from rateslib.fx import Ccy
    from rateslib.fx import FXRateMetricsTrait, CcyValue
    from rateslib.solver import Solver
    from datetime import datetime
    from rateslib.typing_rateslib import CcyStr, ADOrderStrInt
    import numpy as np


class SolverSensitivities(NPV, Protocol):
    """
    Provide finacial valuation sensitivity analysis measured relative to the
    calibrating instruments of a :class:`~rateslib.solver.Solver`.

    For more information see :rust:`Trait SolverSensitivities <instruments/traits/trait.SolverSensitivities.html>`.
    """

    def delta(
        self,
        solver: Solver,
        curves: int | None = None,
        fx: FXRateMetricsTrait | None = None,
        settlement: datetime | None = None,
        forward: datetime | None = None,
        base: CcyStr | None = None,
        exo_vars: list[str] | None = None,
        exo_scalars: list[float] | None = None,
    ) -> tuple[
        str,
        list[tuple[str, str, str, str]],
        list[Ccy],
        np.ndarray[tuple[int], np.dtype[np.float64]],
    ]:
        """
        Return the aggregated NPV of the object, in a single currency.
        """
        npvs = self.npvs(solver, curves, fx, settlement, forward, ADOrder.One)
        return solver.deltas(npvs, base, fx, exo_vars, exo_scalars)
