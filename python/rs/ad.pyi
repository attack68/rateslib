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

from typing import Any, TypeAlias, Self, TYPE_CHECKING

if TYPE_CHECKING:
    from rateslib.typing_rateslib import Number, ADOrderStrInt
    from datetime import datetime
    from .enums import SolverStatus

import numpy as np

Arr1dF64: TypeAlias = "np.ndarray[tuple[int], np.dtype[np.float64]]"
Arr2dF64: TypeAlias = "np.ndarray[tuple[int, int], np.dtype[np.float64]]"
Arr1dObj: TypeAlias = "np.ndarray[tuple[int], np.dtype[np.object_]]"
Arr2dObj: TypeAlias = "np.ndarray[tuple[int, int], np.dtype[np.object_]]"
Arr3dObj: TypeAlias = "np.ndarray[tuple[int, int, int], np.dtype[np.object_]]"

class SolverResult:
    status: SolverStatus
    g: Number
    iterations: int
    time_ms: int
    calc_utc: datetime

    def __init__(
        self,
        status: SolverStatus,
        g: Number,
        iterations: int,
        time: int,
    ): ...


class SolverResultVec:
    status: SolverStatus
    g: list[Number]
    iterations: int
    time_ms: int
    calc_utc: datetime

class _DualOps:
    def __eq__(self, other: Number) -> bool: ...  # type: ignore[override]
    def __lt__(self, other: Number) -> bool: ...
    def __le__(self, other: Number) -> bool: ...
    def __gt__(self, other: Number) -> bool: ...
    def __ge__(self, other: Number) -> bool: ...
    def __neg__(self) -> Self: ...
    def __add__(self, other: Number) -> Self: ...
    def __radd__(self, other: Number) -> Self: ...
    def __sub__(self, other: Number) -> Self: ...
    def __rsub__(self, other: Number) -> Self: ...
    def __mul__(self, other: Number) -> Self: ...
    def __rmul__(self, other: Number) -> Self: ...
    def __truediv__(self, other: Number) -> Self: ...
    def __rtruediv__(self, other: Number) -> Self: ...
    def __pow__(self, power: Number, modulo: int | None = None) -> Self: ...
    def __exp__(self) -> Self: ...
    def __abs__(self) -> float: ...
    def __log__(self) -> Self: ...
    def __norm_cdf__(self) -> Self: ...
    def __norm_inv_cdf__(self) -> Self: ...
    def __float__(self) -> float: ...
    def to_json(self) -> str: ...
    def ptr_eq(self, other: Self) -> bool: ...
    def __repr__(self) -> str: ...
    def grad1(self, vars: list[str]) -> Arr1dF64: ...  # noqa: A002
    def grad2(self, vars: list[str]) -> Arr2dF64: ...  # noqa: A002

class Dual(_DualOps):
    def __init__(self, real: float, vars: list[str], dual: list[float] | None): ...  # noqa: A002
    real: float = ...
    vars: list[str] = ...
    dual: Arr1dF64 = ...
    @classmethod
    def vars_from(
        cls,
        other: Dual,
        real: float,
        vars: list[str],  # noqa: A002
        dual: list[float] | Arr1dF64,
    ) -> Dual: ...
    def to_dual2(self) -> Dual2: ...

class Dual2(_DualOps):
    def __init__(
        self,
        real: float,
        vars: list[str],  # noqa: A002
        dual: list[float] | Arr1dF64,
        dual2: list[float],
    ): ...
    real: float = ...
    vars: list[str] = ...
    dual: Arr1dF64 = ...
    dual2: Arr2dF64 = ...
    @classmethod
    def vars_from(
        cls,
        other: Dual2,
        real: float,
        vars: list[str],  # noqa: A002
        dual: list[float] | Arr1dF64,
        dual2: list[float] | Arr1dF64,
    ) -> Dual2: ...
    def grad1_manifold(self, vars: list[str]) -> list[Dual2]: ...  # noqa: A002
    def to_dual(self) -> Dual: ...

class Variable(_DualOps):
    real: float = ...
    vars: list[str] = ...
    dual: Arr1dF64 = ...
    dual2: Arr2dF64 = ...
    def __init__(self, real: float, vars: list[str], dual: list[float] | None): ...

def _dsolve1(a: list[Any], b: list[Any], allow_lsq: bool) -> list[Dual]: ...
def _dsolve2(a: list[Any], b: list[Any], allow_lsq: bool) -> list[Dual2]: ...
def _fdsolve1(a: Arr2dF64, b: list[Any], allow_lsq: bool) -> list[Dual]: ...
def _fdsolve2(a: Arr2dF64, b: list[Any], allow_lsq: bool) -> list[Dual2]: ...

class ADOrder:
    Zero: ADOrder
    One: ADOrder
    Two: ADOrder

def ift_1dim(
    s: Any,  # Fn(Number, ADOrder) -> Number
    s_tgt: Number,
    algorithm: str,
    ini_args: Any,
    ad_order: ADOrderStrInt | None,
    max_iter: int | None,
    func_tol: float | None,
    step_tol: float | None,
) -> SolverResult: ...
def newton_1dim(
    f: Any,  # Fn(Number, ADOrder) -> (Number, Number)
    g0: float,
    ad_order: ADOrderStrInt | None,
    max_iter: int | None,
    conv_tol: float | None,
    func_tol: float | None,
    grad_tol: float | None,
    step_tol: float | None,
) -> SolverResult: ...
def newton_1dim(
    f: Any,  # Fn(Number, ADOrder) -> (Number, Number)
    g0: list[float],
    ad_order: ADOrderStrInt | None,
    max_iter: int | None,
    conv_tol: float | None,
    func_tol: float | None,
    grad_tol: float | None,
    step_tol: float | None,
) -> SolverResultVec: ...
