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

from typing import TYPE_CHECKING
import numpy as np

from rateslib.rs import SolverStatus, SolverResult

if TYPE_CHECKING:
    from rateslib.typing_rateslib import Number

def quadratic_eqn(
    a: Number, b: Number, c: Number, x0: Number, raise_on_fail: bool = True
) -> SolverResult:
    """
    Solve the quadratic equation, :math:`ax^2 + bx +c = 0`, with error reporting.

    Parameters
    ----------
    a: float, Dual Dual2
        The *a* coefficient value.
    b: float, Dual Dual2
        The *b* coefficient value.
    c: float, Dual Dual2
        The *c* coefficient value.
    x0: float, Dual, Dual2
        The expected solution to discriminate between two possible solutions.
    raise_on_fail: bool, optional
        Whether to raise if unsolved or return a solver result in failed state.

    Returns
    -------
    SolverResult

    Notes
    -----
    If ``a`` is evaluated to be less that 1e-15 in absolute terms then it is treated as zero and the
    equation is solved as a linear equation in ``b`` and ``c`` only.

    Examples
    --------
    .. ipython:: python

       from rateslib.ad import quadratic_eqn

       quadratic_eqn(a=1.0, b=1.0, c=Dual(-6.0, ["c"], []), x0=-2.9)

    """
    discriminant = b**2 - 4 * a * c
    if discriminant < 0.0:
        if raise_on_fail:
            raise ValueError("`quadratic_eqn` has failed to solve: discriminant is less than zero.")
        else:
            return SolverResult(
                status=SolverStatus.FailureInternal,
                g=np.nan,
                iterations=0,
                time=0,
            )

    if abs(a) > 1e-15:  # machine tolerance on normal float64 is 2.22e-16
        sqrt_d = discriminant**0.5
        _1 = (-b + sqrt_d) / (2 * a)
        _2 = (-b - sqrt_d) / (2 * a)
        if abs(x0 - _1) < abs(x0 - _2):
            return SolverResult(
                status=SolverStatus.SuccessClosedForm,
                g=_1,
                iterations=1,
                time=0,
            )
        else:
            return SolverResult(
                status=SolverStatus.SuccessClosedForm,
                g=_2,
                iterations=1,
                time=0,
            )
    else:
        # 'a' is considered too close to zero for the quadratic eqn, solve the linear eqn
        # to avoid division by zero errors
        return SolverResult(
            status=SolverStatus.SuccessClosedForm,
            g=-c / b,
            iterations=1,
            time=0,
        )
