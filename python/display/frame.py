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

from pandas import DataFrame, MultiIndex, Index
import numpy as np
from typing import TYPE_CHECKING

from rateslib import defaults
from rateslib.rs import DefaultManager
from rateslib.ad import Dual, Dual2, Variable

defaults = DefaultManager()

if TYPE_CHECKING:
    from typing import Any


def dfloat(input: float | Dual | Dual2 | Variable) -> float:
    if isinstance(input, float):
        return input
    return input.real


def frame(input: tuple[str, dict[Any, Any]]) -> DataFrame:

    if input[0] == "analytic_rate_fixing_sensitivity":
        unique_rows = set()
        unique_cols = set()
        unique_ccy = set()

        for key, val in input[1].items():
            unique_rows.add(key[1])
            unique_cols.add(key[0])
            unique_ccy.add(str(val.currency))

        columns = MultiIndex.from_product(
            [sorted(list(unique_cols)), sorted(list(unique_ccy))],
            names=["identifier", "display_ccy"],
        )
        df = DataFrame(data=np.nan, columns=columns, index=list(unique_rows))
        for k, v in input[1].items():
            df.loc[k[1], (k[0], str(v.currency))] = dfloat(v.value)

        return df.dropna(axis=1, how="all").sort_index()

    if input[0] == "leg_cashflows" or input[0] == "instrument_cashflows":
        items = []
        for k, v in input[1].items():
            v[defaults.get("headers.identifier")] = k
            # v["Idx"] = k[1]
            items.append(v)
        df = DataFrame(items)

        headers = [
            # defaults.get("headers.leg"),
            # defaults.get("headers.idx"),
            defaults.get("headers.identifier"),
            defaults.get("headers.type"),
            defaults.get("headers.stub_type"),
            defaults.get("headers.u_acc_start"),
            defaults.get("headers.u_acc_end"),
            defaults.get("headers.a_acc_start"),
            defaults.get("headers.a_acc_end"),
            defaults.get("headers.payment"),
            defaults.get("headers.ex_dividend"),
            defaults.get("headers.convention"),
            defaults.get("headers.notional"),
            defaults.get("headers.reference_currency"),
            defaults.get("headers.dcf"),
            defaults.get("headers.currency"),
            defaults.get("headers.fx_fixing"),
            defaults.get("headers.fx_fixing_date"),
            defaults.get("headers.rate"),
            defaults.get("headers.spread"),
            defaults.get("headers.fixing_method"),
            defaults.get("headers.df"),
            defaults.get("headers.npv"),
            defaults.get("headers.cashflow"),
            defaults.get("headers.fx"),
            defaults.get("headers.npv_fx"),
            defaults.get("headers.base"),
            defaults.get("headers.unindexed_cashflow"),
            defaults.get("headers.reference_cashflow"),
            defaults.get("headers.unindexed_reference_cashflow"),
            defaults.get("headers.index_fix_date"),
            defaults.get("headers.index_base_date"),
            defaults.get("headers.index_value"),
            defaults.get("headers.index_ratio"),
            defaults.get("headers.index_base"),
            defaults.get("headers.collateral"),
            defaults.get("headers.pair"),
            defaults.get("headers.expiry"),
            defaults.get("headers.t_e"),
            defaults.get("headers.delivery"),
            defaults.get("headers.model"),
            defaults.get("headers.vol"),
            defaults.get("headers.strike"),
            defaults.get("headers.survival"),
            defaults.get("headers.recovery"),
        ]
        columns = []
        for h in headers:
            if h in df.columns:
                columns.append(h)
        df = df[columns]
        if df.empty:
            return df
        # df = df.sort_values(
        #     by=[defaults.get("headers.identifier"), defaults.get("headers.payment")]
        # ).reset_index(drop=True)
        df = df.reset_index(drop=True)
        return df[columns]

    if input[0] == "solver_delta":
        df = DataFrame(data=input[3]).T
        index = MultiIndex.from_tuples(input[1], names=["type", "solver", "label", "unit"])
        columns = MultiIndex.from_tuples([(str(_),) for _ in input[2]], names=["display_ccy"])
        df.index = index
        df.columns = columns
        return df

    if input[0] == "solver_gamma":
        column_headers = [(str(ccy),) + labels for ccy in input[2] for labels in input[1]]
        columns = MultiIndex.from_tuples(
            column_headers, names=["display_ccy", "type", "solver", "label", "unit"]
        )
        index = MultiIndex.from_tuples(input[1], names=["type", "solver", "label", "unit"])
        df = DataFrame(data=np.nan, index=index, columns=columns, dtype=float)
        for data, ccy in zip(input[3], input[2], strict=True):
            df.loc[:, str(ccy)] = data
        return df

    if input[0] == "dlv":
        df = DataFrame(input[1])
        return df

    if input[0] == "cms":
        flag = True
        prices = dict()
        for k, v in input[1].items():
            if flag:
                coupons, maturities = [], []
                for t in v:
                    coupons.append(t[0])
                    maturities.append(t[1])
                flag = False
            prices[k] = [t[2] for t in v]
        df = DataFrame(data=prices)
        df["Coupon"] = coupons
        df["Maturity"] = maturities
        return df[["Coupon", "Maturity"] + df.columns[:-2].tolist()]

    raise ValueError(f"Cannot parse a DataFrame for unknown format: '{input[0]}'")
