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
from typing import TYPE_CHECKING, Union, TypeAlias

from rateslib.enums import CurveType
from rateslib.curves import index_left, CurveMeta
from rateslib.ad import Number, ADOrder

if TYPE_CHECKING:
    from rateslib.ad import Variable
    from rateslib.scheduling import Adjuster, Convention, Cal, NamedCal, UnionCal

    Calendar: TypeAlias = Union[Cal, NamedCal, UnionCal]


class ExampleUserDefinedCurve:
    def __init__(
        self,
        nodes: dict[datetime, float],
        id: str,
        calendar: Calendar | str | None = None,
        convention: Convention | str | None = None,
        modifier: Adjuster | str | None = None,
        index_base: Number | None = None,
        index_lag: int | None = None,
        collateral: str | None = None,
        credit_recovery_rate: Number | None = None,
        credit_discretization: int | None = None,
    ) -> None:
        self._nodes = dict(sorted(nodes.items()))
        self._id = id
        self._meta = CurveMeta(
            CurveType.DFs,
            calendar,
            convention,
            modifier,
            index_base,
            index_lag,
            collateral,
            credit_recovery_rate,
            credit_discretization,
        )

    ## Trait HomomorphicHash for ExampleUserDefinedCurve

    def hhash(self) -> int:
        h = self.meta_clone().state
        for k, v in self._nodes.items():
            h += hash((k, v))
        unsigned_int_mask = 0xFFFFFFFFFFFFFFFF
        return h & unsigned_int_mask

    def deep_hhash(self) -> int:
        return (
            self.hhash()
        )  # object has no container dependencies so its deep_hhash is equivalent to its hhash

    ## Trait ModelPrerequisites

    def prerequisites(self) -> list[str]:
        return [self._id]

    ## Trait CurveMetrics for ExampleUserDefinedCurve

    def initial(self) -> datetime:
        return list(self._nodes.keys())[0]

    def last(self) -> datetime:
        return list(self._nodes.keys())[-1]

    def curve_type(self) -> CurveType:
        return CurveType.DFs

    def df(self, key: datetime, ad_order: int | str | ADOrder = None) -> Number:
        idx = index_left([_.timestamp() for _ in self._nodes.keys()], key.timestamp())
        (dates, values) = (list(self._nodes.keys()), list(self._nodes.values()))
        (k1, k2) = (dates[idx].timestamp(), dates[idx + 1].timestamp())
        (v1, v2) = (values[idx], values[idx + 1])
        return v1 + (v2 - v1) / (k2 - k1) * (key.timestamp() - k1)

    def meta_clone(self) -> CurveMeta:
        return self._meta

    def id(self) -> str:
        return self._id

    def offset(self) -> int:
        return 1
