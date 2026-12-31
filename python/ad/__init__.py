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

import math
from functools import partial
from statistics import NormalDist
from typing import TYPE_CHECKING, TypeAlias, Union
import numpy as np

from rateslib.rs import (
    Dual,
    Dual2,
    Variable,
    ADOrder,
    _dsolve1,
    _dsolve2,
    _fdsolve1,
    _fdsolve2,
    set_order,
    ift_1dim,
    newton_1dim,
    newton_ndim,
    SolverResult,
    SolverResultVec
)
from rateslib.ad.quadratic import quadratic_eqn

PRECISION = 1e-14
FLOATS = float | np.float16 | np.float32 | np.float64 | np.longdouble
INTS = int | np.int8 | np.int16 | np.int32 | np.int32 | np.int64

Number: TypeAlias = Union[float, Dual, Dual2, Variable]

if TYPE_CHECKING:
    from rateslib.typing_rateslib import (
        # Any,
        Arr1dF64,
        Arr1dObj,
        Arr2dF64,
        Arr2dObj,
        # DualTypes,
        # Number,
        # Result,
        Sequence,
    )


def set_order_convert(
    val: Number, order: int, tag: list[str] | None, vars_from: Dual | Dual2 | None = None
) -> Number:
    """
    Convert a float, :class:`Dual` or :class:`Dual2` type to a specified alternate type with
    tagged variables.

    Parameters
    ----------
    val : float, Dual, Dual2, Variable
        The value to convert.
    order : int
        The AD order to convert the value to if necessary.
    tag : list of str, optional
        The variable name(s) if upcasting a float to a Dual or Dual2
    vars_from : optional, Dual or Dual2
        A pre-existing Dual of correct order from which the Vars are extracted. Improves efficiency
        when given.

    Returns
    -------
    float, Dual, Dual2

    Notes
    -----
    This function is used for AD variable management.

    ``tag`` and ``vars_from`` are only used when floats are upcast and the variables need to be
    specifically define.

    """
    if isinstance(val, FLOATS | INTS):
        _ = [] if tag is None else tag
        if order == 0:
            return float(val)
        elif order == 1:
            if vars_from is None:
                return Dual(val, _, [])
            elif isinstance(vars_from, Dual):
                return Dual.vars_from(vars_from, val, _, [])
            else:
                raise TypeError("`vars_from` must be a Dual when converting to ADOrder:1.")
        elif order == 2:
            if vars_from is None:
                return Dual2(val, _, [], [])
            elif isinstance(vars_from, Dual2):
                return Dual2.vars_from(vars_from, val, _, [], [])
            else:
                raise TypeError("`vars_from` must be a Dual2 when converting to ADOrder:2.")
    # else val is Dual or Dual2 so convert directly
    return set_order(val, order)


def gradient(
    dual: Number,
    vars: Sequence[str] | None = None,  # noqa: A002
    order: int = 1,
    keep_manifold: bool = False,
) -> Arr1dF64 | Arr2dF64:
    """
    Return derivatives of a dual number.

    Parameters
    ----------
    dual : Dual, Dual2, Variable, float
        The dual variable from which to derive derivatives.
    vars : str, tuple, list optional
        Name of the variables which to return gradients for. If not given
        defaults to all vars attributed to the instance.
    order : {1, 2}
        Whether to return the first or second derivative of the dual number.
        Second order will raise if applied to a ``Dual`` and not ``Dual2`` instance.
    keep_manifold : bool
        If ``order`` is 1 and the type is ``Dual2`` one can return a ``Dual2``
        where the ``dual2`` values are converted to ``dual`` values to represent
        a first order manifold of the first derivative (and the ``dual2`` values
        set to zero). Useful for propagation in iterations.

    Returns
    -------
    float, ndarray, Dual2
    """
    _validate_keep_manifold(keep_manifold, order, dual)

    if order == 1:
        if not isinstance(dual, Dual | Dual2 | Variable):
            if isinstance(dual, float | int):
                return np.zeros(shape=(len(vars) if vars is not None else 0,))
            else:
                raise TypeError("Can call `gradient` only on dual-type variables.")
        if isinstance(dual, Variable):
            dual = Dual(dual.real, vars=dual.vars, dual=dual.dual)
        if vars is None and not keep_manifold:
            return dual.dual
        elif vars is not None and not keep_manifold:
            return dual.grad1(vars)
        _ = dual.grad1_manifold(dual.vars if vars is None else vars)  # type: ignore[union-attr]
        return np.asarray(_)

    elif order == 2:
        if not isinstance(dual, Dual | Dual2 | Variable):
            if isinstance(dual, float | int):
                n = len(vars) if vars is not None else 0
                return np.zeros(shape=(n, n))
            else:
                raise TypeError("Can call `gradient` only on dual-type variables.")
        if isinstance(dual, Variable):
            dual = Dual2(dual.real, vars=dual.vars, dual=dual.dual, dual2=[])
        elif isinstance(dual, Dual):
            raise TypeError("Dual type cannot derive second order automatic derivatives.")

        if vars is None:
            return 2.0 * dual.dual2
        else:
            return dual.grad2(vars)
    else:
        raise ValueError("`order` must be in {1, 2} for gradient calculation.")


def _validate_keep_manifold(keep_manifold: bool, order: int, dual: Number) -> None:
    """Validate the keep_manifold argument for gradient."""
    if keep_manifold and not isinstance(dual, Dual2):
        if isinstance(dual, Dual):
            raise TypeError("Dual type cannot perform `keep_manifold`.")
        elif isinstance(dual, Variable):
            raise TypeError("Variable type cannot perform `keep_manifold`.")
        else:
            raise TypeError("Float type cannot perform `keep_manifold`.")


def dual_exp(x: Number) -> Number:
    """
    Calculate the exponential value of a regular int or float or a dual number.

    Parameters
    ----------
    x : int, float, Dual, Dual2, Variable
        Value to calculate exponent of.

    Returns
    -------
    float, Dual, Dual2
    """
    if isinstance(x, Dual | Dual2 | Variable | Variable):
        return x.__exp__()
    return math.exp(x)


def dual_log(x: Number, base: int | None = None) -> Number:
    """
    Calculate the logarithm of a regular int or float or a dual number.

    Parameters
    ----------
    x : int, float, Dual, Dual2, Variable
        Value to calculate exponent of.
    base : int, float, optional
        Base of the logarithm. Defaults to e to compute natural logarithm

    Returns
    -------
    float, Dual, Dual2
    """
    if isinstance(x, Dual | Dual2 | Variable | Variable):
        val = x.__log__()
        if base is None:
            return val
        else:
            return val * (1 / math.log(base))
    elif base is None:
        return math.log(x)
    else:
        return math.log(x, base)


def dual_norm_pdf(x: Number) -> Number:
    """
    Return the standard normal probability density function.

    Parameters
    ----------
    x : float, Dual, Dual2, Variable

    Returns
    -------
    float, Dual, Dual2
    """
    return dual_exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)


def dual_norm_cdf(x: Number) -> Number:
    """
    Return the cumulative standard normal distribution for given value.

    Parameters
    ----------
    x : float, Dual, Dual2, Variable

    Returns
    -------
    float, Dual, Dual2
    """
    if isinstance(x, Dual | Dual2 | Variable):
        return x.__norm_cdf__()
    else:
        return NormalDist().cdf(x)


def dual_inv_norm_cdf(x: Number) -> Number:
    """
    Return the inverse cumulative standard normal distribution for given value.

    Parameters
    ----------
    x : float, Dual, Dual2, Variable

    Returns
    -------
    float, Dual, Dual2
    """
    if isinstance(x, Dual | Dual2 | Variable):
        return x.__norm_inv_cdf__()
    else:
        return NormalDist().inv_cdf(x)


def dual_solve(
    A: Arr2dObj | Arr2dF64,
    b: Arr1dObj | Arr1dF64,
    allow_lsq: bool = False,
    types: tuple[type[float] | type[Dual] | type[Dual2], type[float] | type[Dual] | type[Dual2]] = (
        Dual,
        Dual,
    ),
) -> Arr1dObj | Arr1dF64:
    """
    Solve a linear system of equations involving dual number data types.

    The `x` value is found for the equation :math:`Ax=b`.

    .. warning::

       This method has not yet implemented :class:`~rateslib.dual.Variable` types.

    Parameters
    ----------
    A: 2-d array
        Left side matrix of values.
    b: 1-d array
        Right side vector of values.
    allow_lsq: bool
        Whether to allow solutions for non-square `A`, i.e. when `len(b) > len(x)`.
    types: tuple
        Defining the input data type elements of `A` and `b`, e.g. (float, float) or (Dual, Dual).

    Returns
    -------
    1-d array
    """
    if types == (float, float):
        # Use basic Numpy LinAlg
        if allow_lsq:
            return np.linalg.lstsq(A, b, rcond=None)[0]  # type: ignore[arg-type]
        else:
            return np.linalg.solve(A, b)  # type: ignore[arg-type]

    # Move to Rust implementation
    if types in [(Dual, float), (Dual2, float)]:
        raise TypeError(
            "Not implemented for type crossing. Use (Dual, Dual) or (Dual2, Dual2). It is no less"
            "efficient to preconvert `b` to dual types and then solve.",
        )

    def order_from_type(t: float | Dual | Dual2):
        if t is float:
            return 0
        elif t is Dual:
            return 1
        else:
            return 2

    A_ = np.vectorize(
        partial(set_order_convert, tag=[], order=order_from_type(types[0]), vars_from=None)
    )(A)
    b_ = np.vectorize(
        partial(set_order_convert, tag=[], order=order_from_type(types[1]), vars_from=None)
    )(b)

    a_ = [item for sublist in A_.tolist() for item in sublist]  # 1D array of A_
    b_ = b_[:, 0].tolist()

    if types == (Dual, Dual):
        return np.array(_dsolve1(a_, b_, allow_lsq))[:, None]
    elif types == (Dual2, Dual2):
        return np.array(_dsolve2(a_, b_, allow_lsq))[:, None]
    elif types == (float, Dual):
        return np.array(_fdsolve1(A_, b_, allow_lsq))[:, None]
    elif types == (float, Dual2):
        return np.array(_fdsolve2(A_, b_, allow_lsq))[:, None]
    else:
        raise TypeError(
            "Provided `types` argument are not permitted. Must be a 2-tuple with "
            "elements from {float, Dual, Dual2}"
        )


__all__ = [
    "Dual",
    "Dual2",
    "Variable",
    "ADOrder",
    "SolverResult",
    "SolverResultVec",
    "dual_exp",
    "dual_log",
    "dual_solve",
    "dual_norm_cdf",
    "dual_inv_norm_cdf",
    "gradient",
    "set_order",
    "ift_1dim",
    "newton_1dim",
    "newton_ndim",
    "quadratic_eqn",
]
